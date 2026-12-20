"""Unit tests for deterministic sampling, seed management and manifests."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pandas as pd
import pytest

from aes.config import default_seed, load_protocol
from aes.data.privacy import write_public_json
from aes.data.sampling import (
    MANIFEST_SCHEMA,
    ManifestIntegrityError,
    add_proficiency_stratum,
    build_sample_manifest,
    derive_seed,
    load_manifest,
    manifest_public_summary,
    manifest_sha256,
    proportional_allocation,
    seal_manifest,
    seed_metadata,
    stable_stratum_key,
    stratified_sample_ids,
    verify_manifest,
    write_manifest,
    write_public_manifest_summary,
)
from aes.data.schema import (
    CRITERIA,
    ID_COLUMN,
    TEXT_COLUMN,
    essay_text_sha256,
    proficiency_stratum,
)
from conftest import SyntheticCorpus


def _sampling_frame(n: int = 12) -> pd.DataFrame:
    """Synthetic frame with equal-sized prompt x proficiency cells."""
    rows = []
    prompts = ["Prompt A", "Prompt B", "Prompt C"]
    strata = ["low_1.0_2.5", "middle_3.0_3.5", "high_4.0_5.0"]
    for index in range(n):
        rows.append(
            {
                ID_COLUMN: f"DEV-{index + 1:03d}",
                TEXT_COLUMN: f" Synthetic essay body number {index + 1}. ",
                "prompt": prompts[index % len(prompts)],
                "proficiency_stratum": strata[index % len(strata)],
                "Cohesion": 3.0,
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Seeds
# ---------------------------------------------------------------------------


def test_default_seed_preserved_from_protocol() -> None:
    protocol = load_protocol()
    assert protocol["split"]["seed"] == 42
    assert protocol["split"]["final_n"] is None
    assert protocol["split"]["final_manifest_sha256"] is None
    assert protocol["held_out_execution_authorized"] is False
    assert default_seed() == 42


def test_derive_seed_is_deterministic_and_label_sensitive() -> None:
    first = derive_seed(42, "sampling", '["Prompt A","high_4.0_5.0"]')
    second = derive_seed(42, "sampling", '["Prompt A","high_4.0_5.0"]')
    other_label = derive_seed(42, "sampling", '["Prompt B","high_4.0_5.0"]')
    other_master = derive_seed(43, "sampling", '["Prompt A","high_4.0_5.0"]')
    assert first == second
    assert first != other_label
    assert first != other_master
    assert 0 <= first < 2**64
    with pytest.raises(TypeError):
        derive_seed(True, "x")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        derive_seed("42", "x")  # type: ignore[arg-type]


def test_seed_metadata_describes_rng_and_version() -> None:
    metadata = seed_metadata(42)
    assert metadata["master_seed"] == 42
    assert "random.Random" in metadata["rng"]
    assert "sha256" in metadata["derivation"]
    assert metadata["python_version"]
    with pytest.raises(TypeError):
        seed_metadata(False)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Allocation
# ---------------------------------------------------------------------------


def test_proportional_allocation_preserves_totals_and_capacities() -> None:
    allocation = proportional_allocation({"a": 10, "b": 20, "c": 30}, 10)
    assert sum(allocation.values()) == 10
    # Exact shares 1 2/3, 3 1/3, 5 -> the single remaining seat goes to "a".
    assert allocation == {"a": 2, "b": 3, "c": 5}
    assert proportional_allocation({"a": 10, "b": 20}, 0) == {"a": 0, "b": 0}
    assert proportional_allocation({"a": 2, "b": 3}, 5) == {"a": 2, "b": 3}


def test_proportional_allocation_largest_remainders_and_tie_break() -> None:
    # Exact shares: a=0.5, b=0.5, c=1.0; one remaining seat goes to lexical "a".
    assert proportional_allocation({"b": 1, "a": 1, "c": 2}, 2) == {
        "a": 1,
        "b": 0,
        "c": 1,
    }
    assert proportional_allocation(
        {"b": 1, "a": 1, "c": 2}, 2, tie_break_order=["b", "a", "c"]
    ) == {"a": 0, "b": 1, "c": 1}
    # Largest remainder beats lexical order: exact shares a=0.3, b=0.7 -> b gets seat.
    assert proportional_allocation({"a": 3, "b": 7}, 1) == {"a": 0, "b": 1}


def test_proportional_allocation_sparse_cells_can_receive_zero() -> None:
    allocation = proportional_allocation({"large": 9, "sparse": 1}, 5)
    assert allocation == {"large": 5, "sparse": 0}


@pytest.mark.parametrize(
    "counts,n,error_match",
    [
        ({"a": 1}, -1, "non-negative"),
        ({"a": -1}, 1, "non-negative"),
        ({"a": 2}, 3, "exceeds available"),
        ({"a": 2}, 1.5, "non-negative"),
    ],
)
def test_proportional_allocation_rejects_invalid_inputs(
    counts: dict[str, int], n: int, error_match: str
) -> None:
    with pytest.raises(ValueError, match=error_match):
        proportional_allocation(counts, n)  # type: ignore[arg-type]


def test_proportional_allocation_rejects_bad_tie_break_order() -> None:
    with pytest.raises(ValueError, match="tie_break_order"):
        proportional_allocation({"a": 1, "b": 1}, 1, tie_break_order=["a"])
    with pytest.raises(ValueError, match="tie_break_order"):
        proportional_allocation({"a": 1, "b": 1}, 1, tie_break_order=["a", "a"])


def test_stratum_key_and_proficiency_strata() -> None:
    assert stable_stratum_key(["a", "b"]) == '["a","b"]'
    assert stable_stratum_key(["a", "b"]) != stable_stratum_key(["a,b"])
    assert proficiency_stratum(1.0) == "low_1.0_2.5"
    assert proficiency_stratum(2.5) == "low_1.0_2.5"
    assert proficiency_stratum(3.0) == "middle_3.0_3.5"
    assert proficiency_stratum(3.5) == "middle_3.0_3.5"
    assert proficiency_stratum(4.0) == "high_4.0_5.0"
    assert proficiency_stratum(5.0) == "high_4.0_5.0"
    with pytest.raises(ValueError):
        proficiency_stratum(0.5)


def test_add_proficiency_stratum_uses_overall_only() -> None:
    frame = pd.DataFrame(
        {
            ID_COLUMN: ["D1", "D2", "D3"],
            "Overall": ["1.0", "3.5", "5.0"],
            "Cohesion": ["5.0", "1.0", "1.0"],
        }
    )
    result = add_proficiency_stratum(frame)
    assert result["proficiency_stratum"].tolist() == [
        "low_1.0_2.5",
        "middle_3.0_3.5",
        "high_4.0_5.0",
    ]
    assert "proficiency_stratum" not in frame.columns
    with pytest.raises(ValueError):
        add_proficiency_stratum(pd.DataFrame({ID_COLUMN: ["D1"], "Overall": ["0"]}))


# ---------------------------------------------------------------------------
# Stratified sampling
# ---------------------------------------------------------------------------


def test_stratified_sample_is_deterministic_and_order_invariant() -> None:
    frame = _sampling_frame()
    first = stratified_sample_ids(frame, 4, ["prompt", "proficiency_stratum"], seed=42)
    second = stratified_sample_ids(frame, 4, ["prompt", "proficiency_stratum"], seed=42)
    shuffled = frame.iloc[::-1].reset_index(drop=True)
    third = stratified_sample_ids(
        shuffled, 4, ["prompt", "proficiency_stratum"], seed=42
    )
    assert first == second == third
    assert len(first["selected_ids"]) == 4
    assert len(set(first["selected_ids"])) == 4
    assert first["selected_ids"] == sorted(first["selected_ids"])
    assert sum(first["allocation"].values()) == 4
    assert sum(first["available"].values()) == len(frame)
    for stratum, count in first["allocation"].items():
        assert 0 <= count <= first["available"][stratum]
        selected_in_stratum = sum(
            1 for essay_id in first["selected_ids"] if first["strata"][essay_id] == stratum
        )
        assert selected_in_stratum == count

    different_seed = stratified_sample_ids(
        frame, 4, ["prompt", "proficiency_stratum"], seed=43
    )
    assert different_seed["allocation"] == first["allocation"]
    assert different_seed["selected_ids"] != first["selected_ids"]


def test_stratified_sample_proportional_balance_and_sparse_cells() -> None:
    # Equal group sizes (5/5) and n=3 -> one tie seat goes to lexical first group.
    frame = pd.DataFrame(
        {
            ID_COLUMN: [f"ID-{i:02d}" for i in range(10)],
            TEXT_COLUMN: [f"Text {i}" for i in range(10)],
            "group": ["B"] * 5 + ["A"] * 5,
        }
    )
    result = stratified_sample_ids(frame, 3, ["group"], seed=42)
    assert result["allocation"] == {'["A"]': 2, '["B"]': 1}
    assert result["available"] == {'["A"]': 5, '["B"]': 5}
    for essay_id in result["selected_ids"]:
        expected_group = "A" if result["strata"][essay_id] == '["A"]' else "B"
        assert frame.set_index(ID_COLUMN).loc[essay_id, "group"] == expected_group

    # Sparse stratum (1 of 10) receives zero allocation under n=5.
    sparse = pd.DataFrame(
        {
            ID_COLUMN: [f"ID-{i:02d}" for i in range(10)],
            TEXT_COLUMN: [f"Text {i}" for i in range(10)],
            "group": ["large"] * 9 + ["sparse"],
        }
    )
    sparse_result = stratified_sample_ids(sparse, 5, ["group"], seed=42)
    assert sparse_result["allocation"] == {'["large"]': 5, '["sparse"]': 0}
    assert all(sparse_result["strata"][i] == '["large"]' for i in sparse_result["selected_ids"])


def test_stratified_sample_validation_errors() -> None:
    frame = _sampling_frame()
    with pytest.raises(KeyError, match="Identifier column"):
        stratified_sample_ids(frame, 2, ["prompt"], seed=42, id_column="missing")
    with pytest.raises(KeyError, match="Stratification columns"):
        stratified_sample_ids(frame, 2, ["missing"], seed=42)
    with pytest.raises(ValueError, match="Duplicate identifiers"):
        duplicated = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
        stratified_sample_ids(duplicated, 2, ["prompt"], seed=42)
    with pytest.raises(ValueError, match="Invalid sample size"):
        stratified_sample_ids(frame, 13, ["prompt"], seed=42)
    with pytest.raises(ValueError, match="Invalid sample size"):
        stratified_sample_ids(frame, -1, ["prompt"], seed=42)
    with pytest.raises(ValueError, match="empty frame"):
        stratified_sample_ids(frame.iloc[0:0], 1, ["prompt"], seed=42)
    empty = frame.iloc[0:0]
    assert stratified_sample_ids(empty, 0, ["prompt"], seed=42)["selected_ids"] == []


# ---------------------------------------------------------------------------
# Manifests and integrity verification
# ---------------------------------------------------------------------------


def _manifest_frame(dataset) -> pd.DataFrame:
    frame = add_proficiency_stratum(dataset.development)
    frame["eligibility"] = "preliminary_not_quarantined"
    return frame


def test_manifest_build_is_reproducible_privacy_safe_and_verifiable(
    synthetic_corpus: SyntheticCorpus, tmp_path: Path
) -> None:
    dataset = synthetic_corpus.load(include_raw=False)
    frame = _manifest_frame(dataset)
    manifest = build_sample_manifest(frame, 4, split="development", seed=42)

    assert manifest["schema"] == MANIFEST_SCHEMA
    assert manifest["manifest_version"] == 1
    assert manifest["purpose"] == "dry_run_not_frozen"
    assert manifest["split"] == "development"
    assert manifest["seed"] == 42
    assert manifest["selected_n"] == 4
    assert manifest["requested_n"] == 4
    assert manifest["strata_columns"] == ["prompt", "proficiency_stratum"]
    assert manifest["integrity"]["algorithm"] == "sha256"
    assert manifest["integrity"]["value"] == manifest_sha256(manifest)
    assert len(manifest["records"]) == 4
    assert [record["order"] for record in manifest["records"]] == [1, 2, 3, 4]
    selected_ids = [record["essay_id"] for record in manifest["records"]]
    assert selected_ids == sorted(selected_ids)
    assert all(record["split"] == "development" for record in manifest["records"])
    assert all(len(record["text_sha256"]) == 64 for record in manifest["records"])
    frame_by_id = frame.set_index(ID_COLUMN)
    for record in manifest["records"]:
        assert record["text_sha256"] == essay_text_sha256(
            frame_by_id.loc[record["essay_id"], TEXT_COLUMN]
        )
        assert record["stratum"] == stable_stratum_key(
            [
                frame_by_id.loc[record["essay_id"], "prompt"],
                frame_by_id.loc[record["essay_id"], "proficiency_stratum"],
            ]
        )

    serialized = json.dumps(manifest, sort_keys=True)
    assert "full_text" not in serialized
    assert "Cohesion" not in serialized
    for text in frame[TEXT_COLUMN]:
        assert text not in serialized

    # Reordering the input frame produces an identical manifest.
    shuffled = frame.iloc[::-1].reset_index(drop=True)
    rebuilt = build_sample_manifest(shuffled, 4, split="development", seed=42)
    assert rebuilt == manifest

    # Verification passes for both the manifest and the frame.
    verified = verify_manifest(manifest, frame=frame, expected_split="development", expected_seed=42)
    assert verified["selected_n"] == 4
    assert verify_manifest(seal_manifest(manifest))["integrity"] == manifest["integrity"]

    # Public summary excludes record-level identifiers and hashes.
    summary = manifest_public_summary(manifest)
    summary_serialized = json.dumps(summary, sort_keys=True)
    assert "records" not in summary
    assert summary["contains_private_record_fields"] is False
    assert summary["integrity_sha256"] == manifest["integrity"]["value"]
    for essay_id in selected_ids:
        assert essay_id not in summary_serialized
    for record in manifest["records"]:
        assert record["text_sha256"] not in summary_serialized
        assert record["stratum"] not in summary_serialized
    public_path = write_public_manifest_summary(tmp_path / "public" / "summary.json", manifest)
    write_public_json(tmp_path / "public" / "guard.json", summary)
    assert json.loads(public_path.read_text(encoding="utf-8"))["selected_n"] == 4


def test_manifest_integrity_detects_tampering_and_mismatches(
    synthetic_corpus: SyntheticCorpus, tmp_path: Path
) -> None:
    dataset = synthetic_corpus.load(include_raw=False)
    frame = _manifest_frame(dataset)
    manifest = build_sample_manifest(frame, 4, split="development", seed=42)
    selected_id = manifest["records"][0]["essay_id"]

    tampered = copy.deepcopy(manifest)
    tampered["records"][0]["order"] = 99
    with pytest.raises(ManifestIntegrityError, match="checksum mismatch"):
        verify_manifest(tampered)

    bad_checksum = copy.deepcopy(manifest)
    bad_checksum["integrity"]["value"] = "0" * 64
    with pytest.raises(ManifestIntegrityError, match="checksum mismatch"):
        verify_manifest(bad_checksum)

    with pytest.raises(ManifestIntegrityError, match="split mismatch"):
        verify_manifest(manifest, expected_split="test")
    with pytest.raises(ManifestIntegrityError, match="seed mismatch"):
        verify_manifest(manifest, expected_seed=7)

    altered = frame.copy()
    altered.loc[altered[ID_COLUMN] == selected_id, TEXT_COLUMN] = (
        altered.loc[altered[ID_COLUMN] == selected_id, TEXT_COLUMN].iloc[0] + " "
    )
    with pytest.raises(ManifestIntegrityError, match="Text hash mismatch"):
        verify_manifest(manifest, frame=altered)

    # Even an internally re-sealed manifest is rejected against a frame with
    # missing IDs or inconsistent stratum metadata.
    missing_frame = frame[frame[ID_COLUMN] != selected_id].reset_index(drop=True)
    with pytest.raises(ManifestIntegrityError, match="absent from the supplied frame"):
        verify_manifest(manifest, frame=missing_frame)
    changed_strata = frame.copy()
    changed_strata["proficiency_stratum"] = "high_4.0_5.0"
    with pytest.raises(ManifestIntegrityError, match="Stratum mismatch"):
        verify_manifest(manifest, frame=changed_strata)

    wrong_allocation = copy.deepcopy(manifest)
    first_stratum = next(iter(wrong_allocation["allocation"]))
    wrong_allocation["allocation"][first_stratum]["allocated"] += 1
    resealed = seal_manifest(wrong_allocation)
    with pytest.raises(ManifestIntegrityError, match="allocation count mismatch"):
        verify_manifest(resealed)

    malformed = copy.deepcopy(manifest)
    malformed["records"] = malformed["records"][:-1]
    with pytest.raises(ManifestIntegrityError, match="selected_n"):
        verify_manifest(seal_manifest(malformed))


def test_manifest_write_and_load_roundtrip(
    synthetic_corpus: SyntheticCorpus, tmp_path: Path
) -> None:
    dataset = synthetic_corpus.load(include_raw=False)
    frame = _manifest_frame(dataset)
    manifest = build_sample_manifest(
        frame,
        3,
        split="development",
        seed=42,
        purpose="unit_test_dry_run",
    )
    path = write_manifest(tmp_path / "manifests" / "private" / "dry_run.json", manifest)
    assert path.is_file()
    loaded = load_manifest(path)
    assert loaded == manifest
    assert verify_manifest(path, frame=frame)["selected_n"] == 3
    with pytest.raises(FileNotFoundError):
        load_manifest(tmp_path / "missing.json")
    bad = tmp_path / "bad.json"
    bad.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(ManifestIntegrityError, match="JSON object"):
        load_manifest(bad)


def test_manifest_eligibility_inputs_and_validation(
    synthetic_corpus: SyntheticCorpus,
) -> None:
    dataset = synthetic_corpus.load(include_raw=False)
    frame = _manifest_frame(dataset)
    sequence_manifest = build_sample_manifest(
        frame, 2, split="development", seed=42, eligibility=["ok"] * len(frame)
    )
    assert all(record["eligibility"] == "ok" for record in sequence_manifest["records"])
    string_manifest = build_sample_manifest(
        frame, 2, split="development", seed=42, eligibility="manual_review_ok"
    )
    assert all(
        record["eligibility"] == "manual_review_ok" for record in string_manifest["records"]
    )
    plain_frame = frame.drop(columns=["eligibility"])
    default_manifest = build_sample_manifest(plain_frame, 2, split="development", seed=42)
    assert all(record["eligibility"] == "unspecified" for record in default_manifest["records"])

    with pytest.raises(ValueError, match="split"):
        build_sample_manifest(frame, 2, split="train", seed=42)
    with pytest.raises(KeyError, match="Missing columns"):
        build_sample_manifest(frame.drop(columns=["prompt"]), 2, split="development", seed=42)
    with pytest.raises(ValueError, match="eligibility sequence length"):
        build_sample_manifest(frame, 2, split="development", seed=42, eligibility=["x"])
    with pytest.raises(ValueError, match="Empty essay text"):
        empty_text = frame.copy()
        empty_text.loc[0, TEXT_COLUMN] = "   "
        build_sample_manifest(empty_text, 2, split="development", seed=42)
    duplicated = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="Duplicate identifiers"):
        build_sample_manifest(duplicated, 2, split="development", seed=42)


def test_manifest_preserves_whitespace_sensitive_text_hash() -> None:
    base = " Essay with leading space.\n\nSecond paragraph  "
    altered = "Essay with leading space.\n\nSecond paragraph"
    assert essay_text_sha256(base) != essay_text_sha256(altered)
    frame = pd.DataFrame(
        {
            ID_COLUMN: ["D1", "D2", "D3"],
            TEXT_COLUMN: [base, "Other synthetic text.", "Third synthetic text."],
            "prompt": ["P1", "P1", "P2"],
            "proficiency_stratum": ["low_1.0_2.5", "high_4.0_5.0", "middle_3.0_3.5"],
        }
    )
    manifest = build_sample_manifest(frame, 3, split="development", seed=42)
    by_id = {record["essay_id"]: record for record in manifest["records"]}
    assert by_id["D1"]["text_sha256"] == essay_text_sha256(base)
    assert by_id["D1"]["text_sha256"] != essay_text_sha256(altered)
    verify_manifest(manifest, frame=frame)


def test_theoretical_criteria_are_never_used_by_sampling(
    synthetic_corpus: SyntheticCorpus,
) -> None:
    dataset = synthetic_corpus.load(include_raw=False)
    frame = _manifest_frame(dataset)
    baseline = build_sample_manifest(frame, 4, split="development", seed=42)
    mutated = frame.copy()
    for index, criterion in enumerate(CRITERIA):
        mutated[criterion] = [((i + index) % 9 + 2) / 2 for i in range(len(mutated))]
    mutated["Overall"] = "1.0"
    changed = build_sample_manifest(mutated, 4, split="development", seed=42)
    assert changed["records"] == baseline["records"]
