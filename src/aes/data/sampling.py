"""Deterministic sampling, stratification, seed management and manifest utilities.

T01 implements and tests these reusable utilities only on synthetic fixtures;
no held-out evaluation sample is selected or frozen here. The final sample
size, strata definitions, sparse-cell pooling rule and manifest remain
decisions for the dated final-freeze amendment.

Determinism contract
--------------------
- Identifiers are treated as strings and sorted with Python's stable Unicode
  code-point ordering before sampling.
- Randomness uses Python's `random.Random` (Mersenne Twister, seed version 2)
  with per-purpose/per-stratum seeds derived by SHA-256 from the master seed.
- Proportionate allocations use largest remainders with deterministic lexical
  tie-breaking of stratum keys.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import platform
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd

from aes.data.privacy import write_private_json, write_public_json
from aes.data.schema import (
    ID_COLUMN,
    OVERALL_COLUMN,
    PROMPT_COLUMN,
    TEXT_COLUMN,
    essay_text_sha256,
    parse_score,
    proficiency_stratum,
)
from aes.serialization import to_jsonable

MANIFEST_SCHEMA = "aes.sample_manifest.v1"


class ManifestIntegrityError(ValueError):
    """Raised when a sampling manifest fails checksum or dataset verification."""


# ---------------------------------------------------------------------------
# Seed management
# ---------------------------------------------------------------------------


def derive_seed(master_seed: int, *labels: Any) -> int:
    """Derive a reproducible 64-bit integer seed from a master seed and labels."""
    if not isinstance(master_seed, int) or isinstance(master_seed, bool):
        raise TypeError("master_seed must be an integer")
    payload = "|".join([str(master_seed), *(str(label) for label in labels)])
    digest = hashlib.sha256(payload.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def seed_metadata(master_seed: int) -> dict[str, Any]:
    """Describe seed derivation and RNG implementation for manifests/reports."""
    if not isinstance(master_seed, int) or isinstance(master_seed, bool):
        raise TypeError("master_seed must be an integer")
    return {
        "master_seed": master_seed,
        "derivation": "sha256('|'.join([master_seed, *labels]))[:8] interpreted big-endian",
        "rng": "python random.Random (Mersenne Twister, seed version 2)",
        "sampling_primitive": "random.Random.sample(population_sorted_by_id, k)",
        "python_version": platform.python_version(),
        "ordering": "stable lexicographic Unicode code-point sort by essay_id",
    }


# ---------------------------------------------------------------------------
# Stratification and allocation
# ---------------------------------------------------------------------------


def proportional_allocation(
    stratum_counts: Mapping[str, int],
    n: int,
    *,
    tie_break_order: Sequence[str] | None = None,
) -> dict[str, int]:
    """Proportionate integer allocation by largest remainders.

    Deterministic tie-breaking uses the supplied order or lexical order of
    stratum keys. Raises if n is negative or exceeds available records.
    """
    if not isinstance(n, int) or n < 0:
        raise ValueError("n must be a non-negative integer")
    counts = {str(key): int(value) for key, value in stratum_counts.items()}
    if any(value < 0 for value in counts.values()):
        raise ValueError("stratum counts must be non-negative")
    total = sum(counts.values())
    if n > total:
        raise ValueError(f"requested sample n={n} exceeds available records={total}")
    if n == 0:
        return {key: 0 for key in sorted(counts)}
    if n == total:
        return {key: counts[key] for key in sorted(counts)}

    keys_in_order = (
        [str(key) for key in tie_break_order]
        if tie_break_order is not None
        else sorted(counts)
    )
    if set(keys_in_order) != set(counts) or len(keys_in_order) != len(counts):
        raise ValueError("tie_break_order must contain each stratum key exactly once")
    rank = {key: index for index, key in enumerate(keys_in_order)}

    exact = {key: counts[key] * n / total for key in counts}
    allocation = {key: int(math.floor(exact[key])) for key in counts}
    remaining = n - sum(allocation.values())
    # Largest fractional remainder first; deterministic lexical/key-order tie-break.
    candidates = sorted(
        counts,
        key=lambda key: (-(exact[key] - allocation[key]), rank[key], key),
    )
    for key in candidates:
        if remaining <= 0:
            break
        if allocation[key] < counts[key]:
            allocation[key] += 1
            remaining -= 1
    if remaining != 0:  # pragma: no cover - defensive invariant
        raise RuntimeError("Proportional allocation failed to distribute all seats")
    return {key: allocation[key] for key in sorted(allocation)}


def stable_stratum_key(values: Sequence[Any]) -> str:
    """Encode stratum column values into a collision-free deterministic key."""
    return json.dumps([None if value is None else str(value) for value in values], ensure_ascii=False, separators=(",", ":"))


def add_proficiency_stratum(frame: pd.DataFrame, overall_column: str = OVERALL_COLUMN) -> pd.DataFrame:
    """Return a copy with the proposed three-level proficiency stratum column."""
    if overall_column not in frame.columns:
        raise KeyError(f"Missing Overall column {overall_column!r}")
    result = frame.copy()
    result["proficiency_stratum"] = [
        proficiency_stratum(parse_score(value)) for value in result[overall_column].tolist()
    ]
    return result


@dataclass(frozen=True)
class SampleEntry:
    essay_id: str
    order: int
    stratum: str
    split: str
    text_sha256: str
    eligibility: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "order": self.order,
            "essay_id": self.essay_id,
            "split": self.split,
            "stratum": self.stratum,
            "text_sha256": self.text_sha256,
            "eligibility": self.eligibility,
        }


def _strata_series(
    frame: pd.DataFrame,
    strata_columns: Sequence[str],
) -> pd.Series:
    if not strata_columns:
        return pd.Series(["{}" for _ in range(len(frame))], index=frame.index, dtype="object")
    missing = [column for column in strata_columns if column not in frame.columns]
    if missing:
        raise KeyError(f"Stratification columns missing: {missing}")
    return pd.Series(
        [
            stable_stratum_key([row[column] for column in strata_columns])
            for _, row in frame.iterrows()
        ],
        index=frame.index,
        dtype="object",
    )


def stratified_sample_ids(
    frame: pd.DataFrame,
    n: int,
    strata_columns: Sequence[str],
    *,
    seed: int,
    id_column: str = ID_COLUMN,
) -> dict[str, Any]:
    """Draw a deterministic stratified sample without replacement.

    Returns selected IDs with allocation diagnostics; generic utility used by
    manifest generation and tests. No labels are interpreted.
    """
    if id_column not in frame.columns:
        raise KeyError(f"Identifier column missing: {id_column}")
    ids = frame[id_column].astype(str)
    if ids.duplicated().any():
        raise ValueError("Duplicate identifiers in sampling frame")
    if len(frame) == 0:
        if n != 0:
            raise ValueError("Cannot sample from an empty frame")
        return {"selected_ids": [], "allocation": {}, "available": {}, "strata": {}}
    if not isinstance(n, int) or n < 0 or n > len(frame):
        raise ValueError(f"Invalid sample size n={n} for {len(frame)} records")

    strata = _strata_series(frame, strata_columns)
    available = {
        key: int((strata == key).sum()) for key in sorted(strata.unique().tolist())
    }
    allocation = proportional_allocation(available, n)
    id_by_stratum: dict[str, list[str]] = {
        key: sorted(ids[strata == key].tolist()) for key in available
    }
    selected: list[str] = []
    selected_strata: dict[str, str] = {}
    for key in sorted(available):
        take = allocation[key]
        if take == 0:
            continue
        rng = random.Random(derive_seed(seed, "sampling", key))
        picked = rng.sample(id_by_stratum[key], take)
        selected.extend(picked)
        for essay_id in picked:
            selected_strata[essay_id] = key
    selected_sorted = sorted(selected)
    return {
        "selected_ids": selected_sorted,
        "allocation": allocation,
        "available": available,
        "strata": {essay_id: selected_strata[essay_id] for essay_id in selected_sorted},
    }


# ---------------------------------------------------------------------------
# Manifest generation and integrity
# ---------------------------------------------------------------------------


def _canonical_json(payload: Mapping[str, Any]) -> bytes:
    return json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def manifest_sha256(manifest: Mapping[str, Any]) -> str:
    """SHA-256 over canonical JSON excluding the embedded `integrity` field."""
    body = copy.deepcopy(dict(manifest))
    body.pop("integrity", None)
    return hashlib.sha256(_canonical_json(body)).hexdigest()


def seal_manifest(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """Return a copy of a manifest with a canonical SHA-256 integrity record."""
    body = copy.deepcopy(dict(manifest))
    body.pop("integrity", None)
    digest = manifest_sha256(body)
    body["integrity"] = {
        "algorithm": "sha256",
        "canonicalization": "json_sorted_keys_compact_utf8",
        "value": digest,
    }
    return body


def build_sample_manifest(
    frame: pd.DataFrame,
    n: int,
    *,
    split: str,
    seed: int = 42,
    strata_columns: Sequence[str] = (PROMPT_COLUMN, "proficiency_stratum"),
    id_column: str = ID_COLUMN,
    text_column: str = TEXT_COLUMN,
    eligibility: str | Sequence[Any] | None = None,
    purpose: str = "dry_run_not_frozen",
) -> dict[str, Any]:
    """Build a deterministic private sampling manifest from a prepared frame.

    The frame must already contain only the intended candidate pool (e.g.
    development data for a dry run). T01 never calls this on the held-out test
    split. Manifest includes exact text SHA-256 per selected essay, split,
    stratum, eligibility label and stable order.
    """
    if split not in {"development", "test"}:
        raise ValueError("split must be 'development' or 'test'")
    required = {id_column, text_column, *strata_columns}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise KeyError(f"Missing columns for manifest: {missing}")
    if frame[id_column].astype(str).duplicated().any():
        raise ValueError("Duplicate identifiers in manifest input frame")
    if len(frame) and frame[text_column].astype(str).str.strip().eq("").any():
        raise ValueError("Empty essay text in manifest input frame")

    sampling = stratified_sample_ids(
        frame, n, strata_columns, seed=seed, id_column=id_column
    )
    frame_by_id = frame.set_index(frame[id_column].astype(str), drop=False)
    selected_ids = sampling["selected_ids"]

    if eligibility is None:
        if "eligibility" in frame.columns:
            eligibility_by_id = {
                str(row[id_column]): str(row["eligibility"]) for _, row in frame.iterrows()
            }
        else:
            eligibility_by_id = {essay_id: "unspecified" for essay_id in selected_ids}
    elif isinstance(eligibility, str):
        eligibility_by_id = {essay_id: eligibility for essay_id in selected_ids}
    else:
        if len(eligibility) != len(frame):
            raise ValueError("eligibility sequence length must match frame")
        eligibility_by_id = {
            str(row[id_column]): str(value)
            for (_, row), value in zip(frame.iterrows(), eligibility)
        }

    entries: list[SampleEntry] = []
    for order, essay_id in enumerate(selected_ids, start=1):
        row = frame_by_id.loc[essay_id]
        text = str(row[text_column])
        entries.append(
            SampleEntry(
                essay_id=essay_id,
                order=order,
                stratum=sampling["strata"][essay_id],
                split=split,
                text_sha256=essay_text_sha256(text),
                eligibility=eligibility_by_id[essay_id],
            )
        )

    available = sampling["available"]
    allocation = sampling["allocation"]
    manifest: dict[str, Any] = {
        "manifest_version": 1,
        "schema": MANIFEST_SCHEMA,
        "purpose": purpose,
        "split": split,
        "seed": int(seed),
        "seed_metadata": seed_metadata(seed),
        "sampling_method": "proportional_stratified_without_replacement_largest_remainder",
        "sampling_implementation": "python_random_sample_v1",
        "strata_columns": list(strata_columns),
        "requested_n": int(n),
        "selected_n": len(entries),
        "strata_count": len(available),
        "allocation": {
            key: {"available": available[key], "allocated": allocation.get(key, 0)}
            for key in sorted(available)
        },
        "records": [entry.to_dict() for entry in entries],
    }
    return seal_manifest(to_jsonable(manifest))


def write_manifest(path: str | Path, manifest: Mapping[str, Any]) -> Path:
    """Seal and write a private manifest (must not be committed)."""
    sealed = seal_manifest(manifest)
    return write_private_json(Path(path), sealed)


def load_manifest(path: str | Path) -> dict[str, Any]:
    """Load a manifest JSON file."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {file_path}")
    with file_path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    if not isinstance(manifest, dict):
        raise ManifestIntegrityError("Manifest must be a JSON object")
    return manifest


def verify_manifest(
    manifest_or_path: Mapping[str, Any] | str | Path,
    *,
    frame: pd.DataFrame | None = None,
    expected_split: str | None = None,
    expected_seed: int | None = None,
    id_column: str = ID_COLUMN,
    text_column: str = TEXT_COLUMN,
) -> dict[str, Any]:
    """Verify manifest integrity checksum and optionally match against a frame.

    Checks schema/version, checksum, selected_n/order uniqueness and, when a
    frame is supplied, every selected ID, split, exact text hash and stratum.
    """
    manifest = (
        load_manifest(manifest_or_path)
        if isinstance(manifest_or_path, (str, Path))
        else copy.deepcopy(dict(manifest_or_path))
    )
    if manifest.get("schema") != MANIFEST_SCHEMA or manifest.get("manifest_version") != 1:
        raise ManifestIntegrityError("Unsupported manifest schema or version")
    integrity = manifest.get("integrity")
    if not isinstance(integrity, Mapping):
        raise ManifestIntegrityError("Manifest missing integrity record")
    if integrity.get("algorithm") != "sha256":
        raise ManifestIntegrityError("Unsupported manifest integrity algorithm")
    recorded = integrity.get("value")
    actual = manifest_sha256(manifest)
    if recorded != actual:
        raise ManifestIntegrityError(
            f"Manifest checksum mismatch (recorded {recorded}, recomputed {actual})"
        )
    records = manifest.get("records")
    if not isinstance(records, list):
        raise ManifestIntegrityError("Manifest records must be a list")
    if manifest.get("selected_n") != len(records):
        raise ManifestIntegrityError("Manifest selected_n does not equal record count")
    if expected_split is not None and manifest.get("split") != expected_split:
        raise ManifestIntegrityError(
            f"Manifest split mismatch: {manifest.get('split')!r} != {expected_split!r}"
        )
    if expected_seed is not None and manifest.get("seed") != expected_seed:
        raise ManifestIntegrityError(
            f"Manifest seed mismatch: {manifest.get('seed')!r} != {expected_seed!r}"
        )

    seen_ids: set[str] = set()
    orders: list[int] = []
    allocation_check: dict[str, int] = {}
    for record in records:
        required = {"order", "essay_id", "split", "stratum", "text_sha256", "eligibility"}
        if not isinstance(record, Mapping) or not required.issubset(record):
            raise ManifestIntegrityError("Manifest record missing required fields")
        essay_id = str(record["essay_id"])
        if essay_id in seen_ids:
            raise ManifestIntegrityError(f"Duplicate essay ID in manifest: {essay_id}")
        seen_ids.add(essay_id)
        orders.append(int(record["order"]))
        if record["split"] != manifest.get("split"):
            raise ManifestIntegrityError("Record split disagrees with manifest split")
        if not isinstance(record["text_sha256"], str) or len(record["text_sha256"]) != 64:
            raise ManifestIntegrityError("Invalid text_sha256 in manifest record")
        key = str(record["stratum"])
        allocation_check[key] = allocation_check.get(key, 0) + 1
    if orders != list(range(1, len(records) + 1)):
        raise ManifestIntegrityError("Manifest order must be contiguous 1..selected_n")

    declared_allocation = manifest.get("allocation", {})
    for key, info in declared_allocation.items():
        if int(info.get("allocated", 0)) != allocation_check.get(key, 0):
            raise ManifestIntegrityError(
                f"Manifest allocation count mismatch for stratum {key!r}"
            )
    if sum(allocation_check.values()) != len(records):
        raise ManifestIntegrityError("Manifest stratum allocation sum mismatch")

    if frame is not None:
        if id_column not in frame.columns or text_column not in frame.columns:
            raise KeyError("Verification frame missing identifier or text column")
        frame_ids = frame[id_column].astype(str)
        if frame_ids.duplicated().any():
            raise ManifestIntegrityError("Verification frame has duplicate identifiers")
        frame_by_id = frame.set_index(frame_ids, drop=False)
        missing_ids = sorted(seen_ids.difference(frame_by_id.index))
        if missing_ids:
            raise ManifestIntegrityError(
                f"Manifest contains {len(missing_ids)} IDs absent from the supplied frame"
            )
        strata_columns = list(manifest.get("strata_columns", []))
        missing_cols = [c for c in strata_columns if c not in frame.columns]
        if missing_cols:
            raise KeyError(f"Verification frame missing strata columns: {missing_cols}")
        for record in records:
            essay_id = str(record["essay_id"])
            row = frame_by_id.loc[essay_id]
            actual_hash = essay_text_sha256(str(row[text_column]))
            if actual_hash != record["text_sha256"]:
                raise ManifestIntegrityError(
                    f"Text hash mismatch for manifest essay {essay_id}"
                )
            if strata_columns:
                expected_stratum = stable_stratum_key(
                    [row[column] for column in strata_columns]
                )
                if expected_stratum != record["stratum"]:
                    raise ManifestIntegrityError(
                        f"Stratum mismatch for manifest essay {essay_id}"
                    )
    return manifest


def manifest_public_summary(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """Privacy-safe aggregate summary of a manifest (no IDs, hashes or strata keys)."""
    manifest = verify_manifest(manifest) if "integrity" in manifest else seal_manifest(manifest)
    allocation = manifest.get("allocation", {})
    allocated_values = [int(info.get("allocated", 0)) for info in allocation.values()]
    summary = {
        "schema": manifest["schema"],
        "manifest_version": manifest["manifest_version"],
        "purpose": manifest["purpose"],
        "split": manifest["split"],
        "seed": manifest["seed"],
        "seed_metadata": manifest["seed_metadata"],
        "sampling_method": manifest["sampling_method"],
        "sampling_implementation": manifest.get("sampling_implementation"),
        "requested_n": manifest["requested_n"],
        "selected_n": manifest["selected_n"],
        "strata_count": manifest["strata_count"],
        "allocation_min": min(allocated_values, default=0),
        "allocation_max": max(allocated_values, default=0),
        "integrity_sha256": manifest["integrity"]["value"],
        "contains_private_record_fields": False,
    }
    return summary


def write_public_manifest_summary(path: str | Path, manifest: Mapping[str, Any]) -> Path:
    """Write a privacy-safe manifest summary; never includes IDs or text."""
    return write_public_json(Path(path), manifest_public_summary(manifest))
