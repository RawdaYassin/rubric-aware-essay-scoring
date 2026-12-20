"""Reproducible extraction of the official ELLIPSE rubric from ELL_Rubrics.docx.

The DOCX is read with only the Python standard library (``zipfile`` +
``xml.etree.ElementTree``); no document conversion or third-party parser is
required. Extraction is deliberately table-structural rather than prose-based:

- Verify the source file SHA-256 (and fail closed on mismatch).
- Require exactly one 7x8 table with the documented group header row, an
  ``Overall`` holistic column plus six analytic criteria columns, and five
  score rows ordered 5, 4, 3, 2, 1.
- Extract only the 6 x 5 = 30 analytic descriptor cells; exclude the Overall
  column and all non-table paragraphs (including the glossary).
- Normalize only layout whitespace within each cell: join cell paragraphs with
  a single space, collapse whitespace runs to one ASCII space and strip ends.
  No spelling, punctuation, wording or capitalization correction is applied.
- Re-read the source and verify every one of the 30 extracted descriptors
  against the fresh extraction before returning.
"""

from __future__ import annotations

import hashlib
import re
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from aes.canonical_json import canonical_json_sha256
from aes.data.schema import CRITERIA, OVERALL_COLUMN, SCORE_GRID
from aes.rubrics.canonical import (
    CANONICAL_RUBRIC_SCHEMA_VERSION,
    DOCX_SCORE_LEVEL_ORDER,
    NORMALIZATION,
    SCORE_LEVEL_KEYS,
    normalize_layout_whitespace,
    validate_canonical_rubric,
)
from aes.rubrics.errors import (
    RubricExtractionError,
    RubricSourceHashError,
    RubricValidationError,
)

_DOCX_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
_W = f"{{{_DOCX_NS}}}"
_DOCUMENT_XML = "word/document.xml"
_HEX_SHA256 = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class RubricExtraction:
    """Extraction result plus non-sensitive structural provenance."""

    rubric: dict[str, Any]
    source_path: Path
    source_sha256: str
    documented_sha256: str | None
    table_count: int
    table_rows: int
    table_columns: int
    extracted_descriptor_count: int
    verified_descriptor_count: int
    excluded_overall_cells: int
    ignored_non_table_paragraphs: int


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_source_hash(path: Path, expected_sha256: str | None) -> str:
    actual = _sha256_file(path)
    if expected_sha256 is not None:
        expected = expected_sha256.strip().lower()
        if not _HEX_SHA256.fullmatch(expected):
            raise RubricSourceHashError(
                f"Documented rubric SHA-256 is not a 64-character hex digest: {expected_sha256!r}"
            )
        if actual != expected:
            raise RubricSourceHashError(
                f"Rubric DOCX SHA-256 mismatch for {path.name}: "
                f"expected {expected}, got {actual}"
            )
    return actual


def _load_document_root(path: Path) -> ET.Element:
    if not path.is_file():
        raise FileNotFoundError(f"Rubric source DOCX not found: {path}")
    if not zipfile.is_zipfile(path):
        raise RubricExtractionError(f"Rubric source is not a valid DOCX/ZIP file: {path}")
    try:
        with zipfile.ZipFile(path) as archive:
            try:
                xml_bytes = archive.read(_DOCUMENT_XML)
            except KeyError as exc:
                raise RubricExtractionError(
                    f"Rubric DOCX has no {_DOCUMENT_XML}: {path}"
                ) from exc
    except zipfile.BadZipFile as exc:
        raise RubricExtractionError(f"Cannot read rubric DOCX archive: {path}") from exc
    try:
        return ET.fromstring(xml_bytes)
    except ET.ParseError as exc:
        raise RubricExtractionError(f"Malformed {_DOCUMENT_XML} in rubric DOCX: {exc}") from exc


def _cell_text(cell: ET.Element) -> str:
    """Extract normalized cell text while preserving wording and punctuation.

    Paragraphs inside a cell are joined in document order with a single space;
    run-level text is concatenated without inserted characters. Soft line
    breaks/tabs are treated as layout spaces. Only whitespace runs are collapsed
    and ends stripped.
    """
    paragraphs = cell.findall(f"{_W}p")
    paragraph_texts: list[str] = []
    for paragraph in paragraphs:
        chunks: list[str] = []
        for node in paragraph.iter():
            if node.tag == f"{_W}t":
                chunks.append(node.text or "")
            elif node.tag in {f"{_W}tab", f"{_W}br", f"{_W}cr"}:
                chunks.append(" ")
        paragraph_texts.append("".join(chunks))
    return normalize_layout_whitespace(" ".join(paragraph_texts))


def _validate_criteria_header(labels: list[str]) -> None:
    expected = list(CRITERIA)
    duplicates = sorted({label for label in labels if labels.count(label) > 1})
    missing = [label for label in expected if label not in labels]
    unexpected = [label for label in labels if label not in expected]
    problems: list[str] = []
    if duplicates:
        problems.append(f"duplicate criteria: {duplicates}")
    if missing:
        problems.append(f"missing criteria: {missing}")
    if unexpected:
        problems.append(f"unexpected criteria: {unexpected}")
    if problems:
        raise RubricValidationError(
            "Invalid rubric criteria header: " + "; ".join(problems)
        )
    if labels != expected:
        raise RubricValidationError(
            f"Rubric criteria order mismatch: expected {expected}, found {labels}"
        )


def _extract_table_descriptors(
    root: ET.Element,
) -> tuple[dict[str, dict[str, str]], dict[str, int]]:
    tables = root.findall(f".//{_W}tbl")
    if len(tables) != 1:
        raise RubricExtractionError(
            f"Expected exactly one rubric table in DOCX, found {len(tables)}"
        )
    table = tables[0]
    rows = table.findall(f"{_W}tr")
    if len(rows) != 7:
        raise RubricExtractionError(
            "Expected 7 rubric table rows (2 header rows + 5 score levels), "
            f"found {len(rows)}"
        )

    group_labels = [_cell_text(cell) for cell in rows[0].findall(f"{_W}tc")]
    if "HOLISTIC" not in group_labels or "ANALYTIC" not in group_labels:
        raise RubricExtractionError(
            "Rubric table group header must contain HOLISTIC and ANALYTIC labels"
        )

    header_cells = rows[1].findall(f"{_W}tc")
    if len(header_cells) < 2:
        raise RubricExtractionError("Rubric criteria header row is missing columns")
    header_labels = [_cell_text(cell) for cell in header_cells]
    if header_labels[1] != OVERALL_COLUMN:
        raise RubricValidationError(
            "Rubric header column 1 must be the holistic Overall criterion, "
            f"found {header_labels[1]!r}"
        )
    criteria_labels = header_labels[2:]
    _validate_criteria_header(criteria_labels)

    raw_map: dict[str, dict[str, str]] = {criterion: {} for criterion in CRITERIA}
    seen_levels: list[str] = []
    excluded_overall_cells = 0
    for row_number, row in enumerate(rows[2:], start=2):
        cells = row.findall(f"{_W}tc")
        expected_cells = 2 + len(CRITERIA)
        if len(cells) != expected_cells:
            raise RubricExtractionError(
                f"Rubric score row {row_number} must have {expected_cells} cells, "
                f"found {len(cells)}"
            )
        level = _cell_text(cells[0])
        if level not in SCORE_LEVEL_KEYS:
            raise RubricValidationError(
                f"Rubric score row {row_number} has invalid score level label {level!r}"
            )
        if level in seen_levels:
            raise RubricValidationError(
                f"Rubric table contains duplicate score level {level!r}"
            )
        seen_levels.append(level)
        excluded_overall_cells += 1  # Overall cell (column index 1) intentionally skipped.
        for criterion, cell in zip(CRITERIA, cells[2:]):
            descriptor = _cell_text(cell)
            if descriptor == "":
                raise RubricValidationError(
                    f"Missing descriptor for criterion {criterion!r} at score level {level!r}"
                )
            raw_map[criterion][level] = descriptor

    if tuple(seen_levels) != DOCX_SCORE_LEVEL_ORDER:
        missing = [level for level in DOCX_SCORE_LEVEL_ORDER if level not in seen_levels]
        raise RubricValidationError(
            "Rubric score rows must be ordered 5,4,3,2,1 with all five levels; "
            f"observed {seen_levels}, missing {missing}"
        )

    max_columns = max(len(row.findall(f"{_W}tc")) for row in rows)
    meta = {
        "table_count": 1,
        "table_rows": len(rows),
        "table_columns": max_columns,
        "excluded_overall_cells": excluded_overall_cells,
    }
    return raw_map, meta


def build_canonical_rubric(
    raw_map: dict[str, dict[str, str]],
    *,
    source_filename: str,
    source_sha256: str,
) -> dict[str, Any]:
    """Build and validate the canonical rubric JSON object from raw cell text."""
    descriptors = {
        criterion: {
            level: normalize_layout_whitespace(raw_map[criterion][level])
            for level in SCORE_LEVEL_KEYS
        }
        for criterion in CRITERIA
    }
    rubric: dict[str, Any] = {
        "schema_version": CANONICAL_RUBRIC_SCHEMA_VERSION,
        "source": {
            "filename": source_filename,
            "sha256": source_sha256,
        },
        "criteria_order": list(CRITERIA),
        "score_levels": list(SCORE_LEVEL_KEYS),
        "allowed_scores": list(SCORE_GRID),
        "descriptors": descriptors,
        "normalization": dict(NORMALIZATION),
    }
    validate_canonical_rubric(rubric)
    return rubric


def verify_extracted_against_source(
    rubric: dict[str, Any],
    source_path: str | Path,
) -> int:
    """Re-read the source DOCX and verify all 30 canonical descriptors.

    Returns the number of verified cell associations (30 on success).
    """
    validate_canonical_rubric(rubric)
    root = _load_document_root(Path(source_path))
    raw_map, _ = _extract_table_descriptors(root)
    verified = 0
    for criterion in CRITERIA:
        for level in SCORE_LEVEL_KEYS:
            expected = normalize_layout_whitespace(raw_map[criterion][level])
            actual = rubric["descriptors"][criterion][level]
            if actual != expected:
                raise RubricExtractionError(
                    f"Descriptor verification failed for {criterion!r} at level {level}"
                )
            verified += 1
    if verified != len(CRITERIA) * len(SCORE_LEVEL_KEYS):
        raise RubricExtractionError(
            f"Expected 30 verified descriptor cells, verified {verified}"
        )
    return verified


def extract_rubric_from_docx(
    source_path: str | Path,
    *,
    expected_sha256: str | None = None,
) -> RubricExtraction:
    """Extract, validate and source-verify the canonical ELLIPSE rubric."""
    path = Path(source_path).expanduser()
    source_sha256 = _verify_source_hash(path, expected_sha256)
    root = _load_document_root(path)
    raw_map, meta = _extract_table_descriptors(root)
    rubric = build_canonical_rubric(
        raw_map,
        source_filename=path.name,
        source_sha256=source_sha256,
    )
    verified = verify_extracted_against_source(rubric, path)
    extracted_count = sum(len(levels) for levels in raw_map.values())
    body = root.find(f"{_W}body")
    non_table_paragraphs = (
        len(body.findall(f"{_W}p")) if body is not None else 0
    )
    return RubricExtraction(
        rubric=rubric,
        source_path=path,
        source_sha256=source_sha256,
        documented_sha256=expected_sha256.strip().lower() if expected_sha256 else None,
        table_count=meta["table_count"],
        table_rows=meta["table_rows"],
        table_columns=meta["table_columns"],
        extracted_descriptor_count=extracted_count,
        verified_descriptor_count=verified,
        excluded_overall_cells=meta["excluded_overall_cells"],
        ignored_non_table_paragraphs=non_table_paragraphs,
    )


def extraction_provenance(extraction: RubricExtraction) -> dict[str, Any]:
    """Return non-sensitive provenance metadata (no descriptor text)."""
    rubric = extraction.rubric
    validate_canonical_rubric(rubric)
    source_matches = (
        extraction.source_sha256 == extraction.documented_sha256
        if extraction.documented_sha256 is not None
        else None
    )
    return {
        "schema_version": "aes.rubric_extraction_provenance.v1",
        "source": {
            "filename": rubric["source"]["filename"],
            "sha256": extraction.source_sha256,
            "documented_sha256": extraction.documented_sha256,
            "hash_matches_documented": source_matches,
        },
        "layout": {
            "table_count": extraction.table_count,
            "table_rows": extraction.table_rows,
            "table_columns": extraction.table_columns,
            "descriptor_rows": 5,
            "analytic_criteria_columns": 6,
            "excluded_overall_cells": extraction.excluded_overall_cells,
            "ignored_non_table_paragraphs": extraction.ignored_non_table_paragraphs,
            "excluded_sections": [
                "holistic/analytic group header row",
                "Overall holistic column",
                "supplementary glossary and key terms outside the rubric table",
            ],
        },
        "criteria_order": list(CRITERIA),
        "score_levels": list(SCORE_LEVEL_KEYS),
        "allowed_scores": list(SCORE_GRID),
        "descriptor_counts": {
            "total": len(CRITERIA) * len(SCORE_LEVEL_KEYS),
            "per_criterion": {criterion: 5 for criterion in CRITERIA},
            "extracted": extraction.extracted_descriptor_count,
            "verified_against_source": extraction.verified_descriptor_count,
        },
        "normalization": dict(NORMALIZATION),
        "canonical_rubric_json_sha256": canonical_json_sha256(rubric),
    }
