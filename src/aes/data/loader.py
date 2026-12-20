"""Validated, fail-closed loader for the official ELLIPSE CSV files.

Design principles
-----------------
- Read files read-only; never modify source data.
- Validate existence, SHA-256, exact column order, row counts, identifier
  uniqueness and official split labels before exposing data.
- Verify an order-preserving hash of exact essay text to catch any parser
  alteration (spelling, casing, punctuation, paragraph breaks, whitespace).
- Enforce the 1.0-5.0 half-point grid on the six analytic criteria and the
  separately rated holistic Overall score.
- Expose separate views for essays, prompts, labels, metadata and scorer-safe
  inputs so labels/demographics cannot leak into scorer-facing structures.
- Keep missing metadata explicit (empty string in source) and report it
  through validation summaries rather than silently imputing values.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

import pandas as pd

from aes.config import get_paths, load_data_manifest
from aes.data.schema import (
    CRITERIA,
    DEMOGRAPHIC_COLUMNS,
    FORBIDDEN_SCORER_COLUMNS,
    ID_COLUMN,
    LABEL_COLUMNS,
    LEXICAL_COLUMNS,
    METADATA_COLUMNS,
    NULLABLE_METADATA_COLUMNS,
    PROMPT_COLUMN,
    RAW_FLAG_COLUMNS,
    RAW_ID_COLUMN,
    RAW_RATER_1_COLUMN,
    RAW_RATER_2_COLUMN,
    RAW_SCORE_COLUMNS,
    RAW_TEXT_COLUMN,
    SCORE_GRID,
    SCORER_INPUT_COLUMNS,
    SPLIT_COLUMN,
    TEXT_COLUMN,
    is_valid_grid_score,
    parse_score,
    text_content_sha256,
)


class DatasetError(Exception):
    """Base class for dataset loading/validation failures."""


class DatasetIntegrityError(DatasetError):
    """Raised when file hashes, text hashes or token counts do not match."""


class DatasetSchemaError(DatasetError):
    """Raised when columns, identifiers, dtypes or score grids are invalid."""


@dataclass(frozen=True)
class EllipseDataset:
    """Validated official development/test splits plus optional raw-rater file."""

    development: pd.DataFrame
    test: pd.DataFrame
    raw: pd.DataFrame | None
    manifest: dict[str, Any]
    source_paths: dict[str, Path]

    def split(self, name: str) -> pd.DataFrame:
        normalized = name.strip().lower()
        if normalized in {"development", "dev", "train"}:
            return self.development
        if normalized in {"test", "held_out", "holdout"}:
            return self.test
        raise ValueError(f"Unknown split name: {name!r}")

    def split_names(self) -> tuple[str, ...]:
        return ("development", "test")

    def essays(self, split: str) -> pd.DataFrame:
        """Essay identifiers and exact essay text only (no prompt/labels/meta)."""
        frame = self.split(split)
        return frame.loc[:, [ID_COLUMN, TEXT_COLUMN]].copy()

    def prompts(self, split: str) -> pd.DataFrame:
        """Essay identifiers and original writing prompts only."""
        frame = self.split(split)
        return frame.loc[:, [ID_COLUMN, PROMPT_COLUMN]].copy()

    def labels(self, split: str) -> pd.DataFrame:
        """Identifiers, holistic Overall and six analytic labels only."""
        frame = self.split(split)
        return frame.loc[:, [ID_COLUMN, *LABEL_COLUMNS]].copy()

    def metadata(self, split: str) -> pd.DataFrame:
        """Identifiers plus demographics, lexical features, task and split."""
        frame = self.split(split)
        columns = [
            ID_COLUMN,
            *DEMOGRAPHIC_COLUMNS,
            *LEXICAL_COLUMNS,
            *METADATA_COLUMNS,
        ]
        return frame.loc[:, columns].copy()

    def scorer_inputs(self, split: str) -> pd.DataFrame:
        """Scorer-safe view: identifier, writing prompt, exact essay text only."""
        return build_scorer_inputs(self.split(split))

    def scorer_records(self, split: str) -> list[dict[str, str]]:
        """Scorer-safe records with no label, demographic or lexical keys."""
        safe = self.scorer_inputs(split)
        return safe.to_dict(orient="records")


@dataclass(frozen=True)
class DevelopmentDataset:
    """Development-only view that never opens held-out or raw-rater files."""

    development: pd.DataFrame
    manifest: dict[str, Any]
    source_paths: dict[str, Path]

    def essays(self) -> pd.DataFrame:
        """Development essay identifiers and exact essay text only."""
        return self.development.loc[:, [ID_COLUMN, TEXT_COLUMN]].copy()

    def prompts(self) -> pd.DataFrame:
        """Development essay identifiers and original writing prompts only."""
        return self.development.loc[:, [ID_COLUMN, PROMPT_COLUMN]].copy()

    def labels(self) -> pd.DataFrame:
        """Development identifiers, holistic Overall and six analytic labels."""
        return self.development.loc[:, [ID_COLUMN, *LABEL_COLUMNS]].copy()

    def metadata(self) -> pd.DataFrame:
        """Development identifiers, demographics, lexical features and metadata."""
        columns = [
            ID_COLUMN,
            *DEMOGRAPHIC_COLUMNS,
            *LEXICAL_COLUMNS,
            *METADATA_COLUMNS,
        ]
        return self.development.loc[:, columns].copy()

    def scorer_inputs(self) -> pd.DataFrame:
        """Development scorer-safe view: identifier, prompt and exact text only."""
        return build_scorer_inputs(self.development)

    def scorer_records(self) -> list[dict[str, str]]:
        """Development scorer-safe records with no label/metadata keys."""
        return self.scorer_inputs().to_dict(orient="records")


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute the SHA-256 hex digest of a file without modifying it."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Required dataset file not found: {file_path}")
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_exact_columns(frame: pd.DataFrame, expected: Iterable[str], label: str) -> None:
    expected_list = list(expected)
    actual_list = list(frame.columns)
    if actual_list == expected_list:
        return
    missing = [col for col in expected_list if col not in actual_list]
    unexpected = [col for col in actual_list if col not in expected_list]
    order_diff = [col for col in expected_list if col in actual_list] != [
        col for col in actual_list if col in expected_list
    ]
    details = []
    if missing:
        details.append(f"missing columns: {missing}")
    if unexpected:
        details.append(f"unexpected columns: {unexpected}")
    if order_diff and not missing and not unexpected:
        details.append("column order differs from manifest")
    raise DatasetSchemaError(f"{label}: schema mismatch ({'; '.join(details)})")


def _read_csv_exact(path: Path) -> pd.DataFrame:
    """Read CSV with no implicit NA conversion and string dtype for fidelity."""
    try:
        # Keep every field as a literal string; empty strings represent missing
        # metadata explicitly. Never let pandas coerce identifiers to numbers.
        frame = pd.read_csv(
            path,
            dtype=str,
            keep_default_na=False,
            na_filter=False,
            encoding="utf-8",
            low_memory=False,
        )
    except Exception as exc:  # pragma: no cover - parser error path
        raise DatasetError(f"Failed to parse CSV {path}: {exc}") from exc
    return frame


def _check_manifest_structure(manifest: Mapping[str, Any]) -> None:
    if manifest.get("manifest_version") != 1:
        raise DatasetSchemaError("Unsupported or missing data manifest_version")
    if tuple(manifest.get("criteria", ())) != CRITERIA:
        raise DatasetSchemaError("Manifest criteria order does not match canonical schema")
    grid = tuple(float(x) for x in manifest.get("score_grid", ()))
    if grid != SCORE_GRID:
        raise DatasetSchemaError("Manifest score_grid does not match canonical 9-point grid")
    files = manifest.get("files")
    if not isinstance(files, Mapping):
        raise DatasetSchemaError("Manifest 'files' section is missing")
    for key in ("development", "test", "raw_raters"):
        if key not in files:
            raise DatasetSchemaError(f"Manifest missing file entry: {key}")


def _validate_integrity(path: Path, spec: Mapping[str, Any], label: str, verify_hash: bool) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"{label} file not found: {path}")
    if verify_hash:
        expected_hash = spec.get("sha256")
        if not expected_hash:
            raise DatasetValidationError(f"{label}: manifest has no SHA-256")
        actual_hash = sha256_file(path)
        if actual_hash != expected_hash:
            raise DatasetIntegrityError(
                f"{label}: SHA-256 mismatch for {path.name} "
                f"(expected {expected_hash}, got {actual_hash})"
            )


class DatasetValidationError(DatasetError):
    """Raised for missing/malformed fields and invalid labels."""


def _validate_score_column(series: pd.Series, column: str, label: str) -> pd.Series:
    invalid: list[tuple[int, str]] = []
    for position, raw in enumerate(series.tolist()):
        if not is_valid_grid_score(raw):
            invalid.append((position, raw))
    if invalid:
        sample = ", ".join(repr(value) for _, value in invalid[:5])
        raise DatasetValidationError(
            f"{label}: column {column!r} has {len(invalid)} value(s) outside "
            f"the 1.0-5.0 half-point grid (examples: {sample})"
        )
    return series.map(parse_score).astype("float64")


def _load_final_split(
    path: Path,
    spec: Mapping[str, Any],
    label: str,
    *,
    verify_hashes: bool,
) -> pd.DataFrame:
    _validate_integrity(path, spec, label, verify_hashes)
    frame = _read_csv_exact(path)

    expected_rows = int(spec["rows"])
    if len(frame) != expected_rows:
        raise DatasetIntegrityError(
            f"{label}: expected {expected_rows} rows, found {len(frame)}"
        )
    _require_exact_columns(frame, spec["columns"], label)

    # Verify exact text preservation before any further transformation.
    expected_text_hash = spec.get("text_content_sha256")
    if expected_text_hash:
        actual_text_hash = text_content_sha256(frame[spec["text_column"]].tolist())
        if actual_text_hash != expected_text_hash:
            raise DatasetIntegrityError(
                f"{label}: exact essay-text content hash mismatch "
                f"(expected {expected_text_hash}, got {actual_text_hash})"
            )

    id_col = spec["id_column"]
    text_col = spec["text_column"]
    split_col = spec.get("split_column", SPLIT_COLUMN)
    split_value = spec["split_indicator"]

    missing_id = frame[id_col].str.strip() == ""
    if missing_id.any():
        raise DatasetValidationError(f"{label}: {int(missing_id.sum())} missing essay identifiers")
    if frame[id_col].duplicated().any():
        raise DatasetSchemaError(
            f"{label}: {int(frame[id_col].duplicated().sum())} duplicate essay identifiers"
        )

    missing_text = frame[text_col].str.strip() == ""
    if missing_text.any():
        raise DatasetValidationError(f"{label}: {int(missing_text.sum())} missing essay texts")

    missing_prompt = frame[PROMPT_COLUMN].str.strip() == ""
    if missing_prompt.any():
        raise DatasetValidationError(f"{label}: {int(missing_prompt.sum())} missing writing prompts")

    if (frame[split_col] != split_value).any():
        observed = sorted(frame.loc[frame[split_col] != split_value, split_col].unique().tolist())
        raise DatasetSchemaError(
            f"{label}: split indicator {split_col!r} expected {split_value!r}, observed {observed}"
        )

    if "task" in frame.columns and (frame["task"].str.strip() == "").any():
        raise DatasetValidationError(f"{label}: missing task values")

    # Fail clearly on missing values in every non-nullable column.
    nullable = set(NULLABLE_METADATA_COLUMNS)
    for column in frame.columns:
        empty = frame[column].str.strip() == ""
        if column in nullable:
            continue
        if empty.any() and column not in {text_col}:
            raise DatasetValidationError(
                f"{label}: {int(empty.sum())} missing value(s) in required column {column!r}"
            )

    # Numeric lexical features: parse and type explicitly.
    for column in LEXICAL_COLUMNS:
        parsed = pd.to_numeric(frame[column], errors="coerce")
        if parsed.isna().any():
            raise DatasetValidationError(
                f"{label}: {int(parsed.isna().sum())} non-numeric value(s) in {column!r}"
            )
        frame[column] = parsed.astype("float64")

    # Labels and holistic score: enforce the 9-point half-point grid.
    for column in LABEL_COLUMNS:
        frame[column] = _validate_score_column(frame[column], column, label)

    # Keep exact text, IDs, prompts and metadata as strings; no cleaning applied.
    return frame


def _load_raw_raters(
    path: Path,
    spec: Mapping[str, Any],
    label: str,
    *,
    verify_hashes: bool,
) -> pd.DataFrame:
    _validate_integrity(path, spec, label, verify_hashes)
    frame = _read_csv_exact(path)

    expected_rows = int(spec["rows"])
    if len(frame) != expected_rows:
        raise DatasetIntegrityError(
            f"{label}: expected {expected_rows} rows, found {len(frame)}"
        )
    _require_exact_columns(frame, spec["columns"], label)

    expected_text_hash = spec.get("text_content_sha256")
    if expected_text_hash:
        actual_text_hash = text_content_sha256(
            frame[spec.get("text_column", RAW_TEXT_COLUMN)].tolist()
        )
        if actual_text_hash != expected_text_hash:
            raise DatasetIntegrityError(
                f"{label}: exact raw text content hash mismatch "
                f"(expected {expected_text_hash}, got {actual_text_hash})"
            )

    id_col = spec.get("id_column", RAW_ID_COLUMN)
    text_col = spec.get("text_column", RAW_TEXT_COLUMN)
    if frame[text_col].str.strip().eq("").any():
        raise DatasetValidationError(
            f"{label}: {int(frame[text_col].str.strip().eq('').sum())} empty raw texts"
        )
    if not spec.get("allow_missing_ids", False) and frame[id_col].str.strip().eq("").any():
        raise DatasetValidationError(f"{label}: missing raw identifiers are not permitted")

    # Parse numeric raw-rating columns; missing values stay explicit as NaN for
    # the linkage audit (which reports invalid/missing individual ratings).
    for column in RAW_SCORE_COLUMNS:
        raw_values = frame[column].str.strip()
        parsed = pd.to_numeric(raw_values.replace("", pd.NA), errors="coerce")
        unparseable = parsed.isna() & raw_values.ne("")
        if unparseable.any():
            raise DatasetValidationError(
                f"{label}: {int(unparseable.sum())} non-numeric value(s) in {column!r}"
            )
        frame[column] = parsed.astype("Float64")

    for column in RAW_FLAG_COLUMNS:
        raw_values = frame[column].str.strip()
        parsed = pd.to_numeric(raw_values, errors="coerce")
        if parsed.isna().any() or not parsed.isin([0, 1]).all():
            raise DatasetValidationError(
                f"{label}: {column!r} must contain binary 0/1 flags"
            )
        frame[column] = parsed.astype("Int64")

    for column in (RAW_RATER_1_COLUMN, RAW_RATER_2_COLUMN):
        if frame[column].str.strip().eq("").any():
            raise DatasetValidationError(
                f"{label}: missing rater identifiers in {column!r}"
            )
    return frame


def assert_no_forbidden_scorer_columns(columns: Iterable[str]) -> None:
    """Raise if any label, demographic, lexical or bookkeeping column is present."""
    present = set(columns)
    forbidden = sorted(present.intersection(FORBIDDEN_SCORER_COLUMNS))
    if forbidden:
        raise DatasetValidationError(
            f"Scorer-facing input contains forbidden columns: {forbidden}"
        )


def build_scorer_inputs(frame: pd.DataFrame) -> pd.DataFrame:
    """Return an isolated copy containing only identifier, prompt and exact text.

    The identifier is bookkeeping only and must stay outside the rendered
    prompt. No gold label, holistic score, demographic, lexical feature, rater
    field or split indicator is retained.
    """
    required = {ID_COLUMN, PROMPT_COLUMN, TEXT_COLUMN}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise DatasetSchemaError(f"Cannot build scorer inputs; missing columns: {missing}")
    safe = frame.loc[:, [ID_COLUMN, PROMPT_COLUMN, TEXT_COLUMN]].copy(deep=True)
    if list(safe.columns) != list(SCORER_INPUT_COLUMNS):
        raise DatasetValidationError("Scorer input column order is unexpected")
    assert_no_forbidden_scorer_columns(safe.columns)
    return safe


def validate_scorer_payload_keys(payload: Mapping[str, Any]) -> None:
    """Validate a single scorer payload mapping has no forbidden keys."""
    forbidden = sorted(set(payload.keys()).intersection(FORBIDDEN_SCORER_COLUMNS))
    if forbidden:
        raise DatasetValidationError(
            f"Scorer payload contains forbidden keys: {forbidden}"
        )
    allowed = {"text_id_kaggle", "prompt", "full_text", "essay_id", "writing_prompt", "essay_text"}
    unexpected = sorted(set(payload.keys()).difference(allowed))
    if unexpected:
        raise DatasetValidationError(f"Scorer payload contains unexpected keys: {unexpected}")


def load_development_only(
    *,
    corpus_dir: str | Path | None = None,
    manifest_path: str | Path | None = None,
    validate_hashes: bool = True,
) -> DevelopmentDataset:
    """Load and validate only the development split.

    This development-only accessor never opens the held-out test CSV or the
    raw-rater CSV. It validates the manifest structure and the development
    file hash, row count, column layout, exact text-content hash, split
    indicator and score grid. Held-out manifest entries are not opened or
    hash-checked here; use ``load_ellipse`` when the official test split or raw
    rater file is explicitly required.
    """
    paths = get_paths(corpus_dir=corpus_dir)
    manifest_file = Path(manifest_path) if manifest_path is not None else paths.data_manifest
    manifest = load_data_manifest(manifest_file)
    _check_manifest_structure(manifest)

    corpus_path = Path(corpus_dir).expanduser().resolve() if corpus_dir is not None else paths.corpus_dir
    files_spec = manifest["files"]
    dev_spec = files_spec["development"]
    dev_path = corpus_path / dev_spec["filename"]
    development = _load_final_split(
        dev_path,
        dev_spec,
        "development",
        verify_hashes=validate_hashes,
    )

    expected_dev = int(dev_spec["rows"])
    counts = manifest.get("official_counts", {})
    if counts and int(counts.get("development", expected_dev)) != expected_dev:
        raise DatasetIntegrityError(
            "Manifest official development count is inconsistent with file row count"
        )

    return DevelopmentDataset(
        development=development,
        manifest=manifest,
        source_paths={"development": dev_path},
    )


def load_ellipse(
    *,
    corpus_dir: str | Path | None = None,
    manifest_path: str | Path | None = None,
    include_raw: bool = True,
    validate_hashes: bool = True,
) -> EllipseDataset:
    """Load and validate the official ELLIPSE development/test splits.

    Fails closed on missing files, hash mismatches, schema changes, wrong row
    counts, malformed identifiers/labels, duplicate identifiers or ID overlap
    between official partitions. Never merges or re-splits partitions.
    """
    paths = get_paths(corpus_dir=corpus_dir)
    manifest_file = Path(manifest_path) if manifest_path is not None else paths.data_manifest
    manifest = load_data_manifest(manifest_file)
    _check_manifest_structure(manifest)

    corpus_path = Path(corpus_dir).expanduser().resolve() if corpus_dir is not None else paths.corpus_dir
    files_spec = manifest["files"]

    source_paths: dict[str, Path] = {}
    for key in ("development", "test", "raw_raters"):
        source_paths[key] = corpus_path / files_spec[key]["filename"]

    dev = _load_final_split(
        source_paths["development"],
        files_spec["development"],
        "development",
        verify_hashes=validate_hashes,
    )
    test = _load_final_split(
        source_paths["test"],
        files_spec["test"],
        "test",
        verify_hashes=validate_hashes,
    )

    counts = manifest.get("official_counts", {})
    expected_dev = int(files_spec["development"]["rows"])
    expected_test = int(files_spec["test"]["rows"])
    if counts and (
        int(counts.get("development", expected_dev)) != expected_dev
        or int(counts.get("test", expected_test)) != expected_test
        or int(counts.get("total", expected_dev + expected_test)) != expected_dev + expected_test
    ):
        raise DatasetIntegrityError("Manifest official counts are inconsistent with file row counts")

    overlap_ids = set(dev[ID_COLUMN]).intersection(set(test[ID_COLUMN]))
    if overlap_ids:
        raise DatasetSchemaError(
            f"Official split integrity violation: {len(overlap_ids)} shared essay identifiers"
        )

    raw = (
        _load_raw_raters(
            source_paths["raw_raters"],
            files_spec["raw_raters"],
            "raw_raters",
            verify_hashes=validate_hashes,
        )
        if include_raw
        else None
    )

    return EllipseDataset(
        development=dev,
        test=test,
        raw=raw,
        manifest=manifest,
        source_paths=source_paths,
    )


def missingness_summary(frame: pd.DataFrame) -> dict[str, dict[str, int | float]]:
    """Explicit missingness report treating empty strings as missing."""
    total = len(frame)
    summary: dict[str, dict[str, int | float]] = {}
    for column in frame.columns:
        series = frame[column]
        if pd.api.types.is_numeric_dtype(series) or str(series.dtype) in {"Int64", "Float64"}:
            count = int(series.isna().sum())
        else:
            count = int(series.astype(str).str.strip().eq("").sum())
        summary[column] = {
            "missing_n": count,
            "missing_fraction": (count / total) if total else 0.0,
        }
    return summary
