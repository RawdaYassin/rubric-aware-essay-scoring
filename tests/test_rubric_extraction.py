"""Synthetic tests for reproducible ELLIPSE rubric DOCX extraction."""

from __future__ import annotations

import copy
import hashlib
import json
import zipfile
from pathlib import Path

import pytest

from aes.canonical_json import canonical_json_sha256, canonical_json_text
from aes.config import load_rubric_config
from aes.data.schema import CRITERIA, SCORE_GRID
from aes.rubrics.canonical import (
    NORMALIZATION,
    SCORE_LEVEL_KEYS,
    validate_canonical_rubric,
)
from aes.rubrics.errors import (
    RubricExtractionError,
    RubricSourceHashError,
    RubricValidationError,
)
from aes.rubrics.extraction import (
    extract_rubric_from_docx,
    extraction_provenance,
    normalize_layout_whitespace,
    verify_extracted_against_source,
)
from rubric_docx import build_synthetic_rubric_docx, write_docx_with_document_xml


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_synthetic_docx_extracts_exactly_six_by_five_and_excludes_overall_glossary(
    tmp_path: Path,
) -> None:
    docx_path = tmp_path / "ELL_Rubrics.docx"
    expected = build_synthetic_rubric_docx(docx_path)
    extraction = extract_rubric_from_docx(docx_path, expected_sha256=_sha256(docx_path))

    assert extraction.table_count == 1
    assert extraction.table_rows == 7
    assert extraction.table_columns == 8
    assert extraction.extracted_descriptor_count == 30
    assert extraction.verified_descriptor_count == 30
    assert extraction.excluded_overall_cells == 5
    assert extraction.source_sha256 == _sha256(docx_path)
    assert extraction.documented_sha256 == _sha256(docx_path)

    rubric = extraction.rubric
    validate_canonical_rubric(rubric)
    assert rubric["criteria_order"] == list(CRITERIA)
    assert rubric["score_levels"] == list(SCORE_LEVEL_KEYS)
    assert rubric["allowed_scores"] == list(SCORE_GRID)
    assert list(rubric["descriptors"]) == list(CRITERIA)
    for criterion in CRITERIA:
        assert list(rubric["descriptors"][criterion]) == list(SCORE_LEVEL_KEYS)
        for level in SCORE_LEVEL_KEYS:
            assert (
                rubric["descriptors"][criterion][level]
                == expected[(criterion, level)]
            )
    serialized = canonical_json_text(rubric)
    assert "Overall holistic sentinel" not in serialized
    assert "MUST_NOT_APPEAR" not in serialized
    assert "GLOSSARY_SENTINEL" not in serialized
    assert "Synthetic Rubric Title SENTINEL" not in serialized
    assert "EXTRA_TABLE_SENTINEL" not in serialized


def test_extraction_is_deterministic_and_provenance_omits_descriptor_text(
    tmp_path: Path,
) -> None:
    docx_path = tmp_path / "ELL_Rubrics.docx"
    expected = build_synthetic_rubric_docx(docx_path)
    first = extract_rubric_from_docx(docx_path, expected_sha256=_sha256(docx_path))
    second = extract_rubric_from_docx(docx_path, expected_sha256=_sha256(docx_path))
    assert first.rubric == second.rubric
    assert canonical_json_sha256(first.rubric) == canonical_json_sha256(second.rubric)
    provenance_first = extraction_provenance(first)
    provenance_second = extraction_provenance(second)
    assert provenance_first == provenance_second
    assert provenance_first["source"]["hash_matches_documented"] is True
    assert provenance_first["descriptor_counts"] == {
        "total": 30,
        "per_criterion": {criterion: 5 for criterion in CRITERIA},
        "extracted": 30,
        "verified_against_source": 30,
    }
    assert provenance_first["canonical_rubric_json_sha256"] == canonical_json_sha256(
        first.rubric
    )
    serialized = canonical_json_text(provenance_first)
    for descriptor in expected.values():
        assert descriptor not in serialized
    assert "synthetic" not in serialized.lower()
    assert "sentinel" not in serialized.lower()


def test_layout_whitespace_normalization_preserves_words_punctuation_and_typos(
    tmp_path: Path,
) -> None:
    docx_path = tmp_path / "ELL_Rubrics.docx"
    override_texts = [
        "  Uses   two  spaces, (parentheses), \"quotes\"  and em\u2014dash; ",
        "keeps  inappropri ately and capitalizatio n as source; caf\u00e9 na\u00efve  ",
    ]
    build_synthetic_rubric_docx(
        docx_path,
        overrides={("Cohesion", "5"): override_texts},
    )
    extraction = extract_rubric_from_docx(docx_path, expected_sha256=_sha256(docx_path))
    value = extraction.rubric["descriptors"]["Cohesion"]["5"]
    assert value == (
        'Uses two spaces, (parentheses), "quotes" and em\u2014dash; '
        "keeps inappropri ately and capitalizatio n as source; caf\u00e9 na\u00efve"
    )
    assert normalize_layout_whitespace("  a\t\n b  ") == "a b"


def test_source_hash_mismatch_and_malformed_hash_fail(tmp_path: Path) -> None:
    docx_path = tmp_path / "ELL_Rubrics.docx"
    build_synthetic_rubric_docx(docx_path)
    with pytest.raises(RubricSourceHashError, match="SHA-256 mismatch"):
        extract_rubric_from_docx(docx_path, expected_sha256="0" * 64)
    with pytest.raises(RubricSourceHashError, match="64-character hex"):
        extract_rubric_from_docx(docx_path, expected_sha256="not-a-hash")


def test_invalid_docx_container_structure_fails(tmp_path: Path) -> None:
    not_zip = tmp_path / "bad.docx"
    not_zip.write_bytes(b"not a zip")
    with pytest.raises(RubricExtractionError, match="not a valid DOCX"):
        extract_rubric_from_docx(not_zip, expected_sha256=_sha256(not_zip))

    no_document = tmp_path / "empty.docx"
    with zipfile.ZipFile(no_document, "w") as archive:
        archive.writestr("word/other.xml", "<root/>")
    with pytest.raises(RubricExtractionError, match="word/document.xml"):
        extract_rubric_from_docx(no_document, expected_sha256=_sha256(no_document))

    malformed = tmp_path / "malformed.docx"
    write_docx_with_document_xml(malformed, "<w:document>")
    with pytest.raises(RubricExtractionError, match="Malformed"):
        extract_rubric_from_docx(malformed, expected_sha256=_sha256(malformed))

    no_table = tmp_path / "no_table.docx"
    build_synthetic_rubric_docx(no_table, include_table=False)
    with pytest.raises(RubricExtractionError, match="exactly one rubric table"):
        extract_rubric_from_docx(no_table, expected_sha256=_sha256(no_table))

    two_tables = tmp_path / "two_tables.docx"
    build_synthetic_rubric_docx(two_tables, extra_tables=1)
    with pytest.raises(RubricExtractionError, match="found 2"):
        extract_rubric_from_docx(two_tables, expected_sha256=_sha256(two_tables))

    wrong_group = tmp_path / "wrong_group.docx"
    build_synthetic_rubric_docx(wrong_group, group_labels=("", "HOLISTIC", "OTHER"))
    with pytest.raises(RubricExtractionError, match="HOLISTIC and ANALYTIC"):
        extract_rubric_from_docx(wrong_group, expected_sha256=_sha256(wrong_group))

    wrong_overall = tmp_path / "wrong_overall.docx"
    build_synthetic_rubric_docx(wrong_overall, overall_header="HolisticScore")
    with pytest.raises(RubricValidationError, match="Overall"):
        extract_rubric_from_docx(wrong_overall, expected_sha256=_sha256(wrong_overall))


def test_missing_duplicate_and_unexpected_criteria_fail(tmp_path: Path) -> None:
    missing_path = tmp_path / "missing.docx"
    build_synthetic_rubric_docx(missing_path, criteria=list(CRITERIA[:-1]))
    with pytest.raises(RubricValidationError, match="missing criteria"):
        extract_rubric_from_docx(missing_path, expected_sha256=_sha256(missing_path))

    duplicate_labels = list(CRITERIA)
    duplicate_labels[1] = "Cohesion"
    duplicate_path = tmp_path / "duplicate.docx"
    build_synthetic_rubric_docx(duplicate_path, criteria=duplicate_labels)
    with pytest.raises(RubricValidationError, match="duplicate criteria"):
        extract_rubric_from_docx(duplicate_path, expected_sha256=_sha256(duplicate_path))

    unexpected_labels = list(CRITERIA)
    unexpected_labels[-1] = "Fluency"
    unexpected_path = tmp_path / "unexpected.docx"
    build_synthetic_rubric_docx(unexpected_path, criteria=unexpected_labels)
    with pytest.raises(RubricValidationError, match="unexpected criteria"):
        extract_rubric_from_docx(
            unexpected_path, expected_sha256=_sha256(unexpected_path)
        )

    reordered = ["Syntax", "Cohesion", "Vocabulary", "Phraseology", "Grammar", "Conventions"]
    reordered_path = tmp_path / "reordered.docx"
    build_synthetic_rubric_docx(reordered_path, criteria=reordered)
    with pytest.raises(RubricValidationError, match="order mismatch"):
        extract_rubric_from_docx(reordered_path, expected_sha256=_sha256(reordered_path))


def test_missing_or_invalid_score_level_descriptors_fail(tmp_path: Path) -> None:
    empty_path = tmp_path / "empty_descriptor.docx"
    build_synthetic_rubric_docx(
        empty_path, overrides={("Cohesion", "3"): ["   "]}
    )
    with pytest.raises(RubricValidationError, match="Missing descriptor"):
        extract_rubric_from_docx(empty_path, expected_sha256=_sha256(empty_path))

    whitespace_path = tmp_path / "whitespace_descriptor.docx"
    build_synthetic_rubric_docx(
        whitespace_path, overrides={("Grammar", "2"): ["\t\n  "]}
    )
    with pytest.raises(RubricValidationError, match="Missing descriptor"):
        extract_rubric_from_docx(
            whitespace_path, expected_sha256=_sha256(whitespace_path)
        )

    invalid_level_path = tmp_path / "invalid_level.docx"
    build_synthetic_rubric_docx(
        invalid_level_path, level_labels=["5", "4", "3", "2", "6"]
    )
    with pytest.raises(RubricValidationError, match="invalid score level"):
        extract_rubric_from_docx(
            invalid_level_path, expected_sha256=_sha256(invalid_level_path)
        )

    duplicate_level_path = tmp_path / "duplicate_level.docx"
    build_synthetic_rubric_docx(
        duplicate_level_path, level_labels=["5", "4", "4", "2", "1"]
    )
    with pytest.raises(RubricValidationError, match="duplicate score level"):
        extract_rubric_from_docx(
            duplicate_level_path, expected_sha256=_sha256(duplicate_level_path)
        )

    missing_row_path = tmp_path / "missing_row.docx"
    build_synthetic_rubric_docx(
        missing_row_path, level_labels=["5", "4", "3", "2"]
    )
    with pytest.raises(RubricExtractionError, match="Expected 7 rubric table rows"):
        extract_rubric_from_docx(
            missing_row_path, expected_sha256=_sha256(missing_row_path)
        )


def test_canonical_rubric_validator_rejects_mutations(tmp_path: Path) -> None:
    docx_path = tmp_path / "ELL_Rubrics.docx"
    build_synthetic_rubric_docx(docx_path)
    rubric = extract_rubric_from_docx(docx_path).rubric

    missing = copy.deepcopy(rubric)
    del missing["descriptors"]["Grammar"]
    with pytest.raises(RubricValidationError, match="criteria keys mismatch"):
        validate_canonical_rubric(missing)

    extra = copy.deepcopy(rubric)
    extra["descriptors"]["Overall"] = {"1": "x", "2": "x", "3": "x", "4": "x", "5": "x"}
    with pytest.raises(RubricValidationError, match="Overall"):
        validate_canonical_rubric(extra)

    missing_level = copy.deepcopy(rubric)
    del missing_level["descriptors"]["Cohesion"]["3"]
    with pytest.raises(RubricValidationError, match="levels 1-5"):
        validate_canonical_rubric(missing_level)

    bad_whitespace = copy.deepcopy(rubric)
    bad_whitespace["descriptors"]["Cohesion"]["1"] += "  extra"
    with pytest.raises(RubricValidationError, match="not normalized"):
        validate_canonical_rubric(bad_whitespace)

    bad_grid = copy.deepcopy(rubric)
    bad_grid["allowed_scores"] = [1.0, 2.0, 3.0, 4.0, 5.0]
    with pytest.raises(RubricValidationError, match="allowed_scores"):
        validate_canonical_rubric(bad_grid)

    changed_order = copy.deepcopy(rubric)
    changed_order["criteria_order"][0], changed_order["criteria_order"][1] = (
        changed_order["criteria_order"][1],
        changed_order["criteria_order"][0],
    )
    with pytest.raises(RubricValidationError, match="criteria_order"):
        validate_canonical_rubric(changed_order)


def test_verify_extracted_against_source_detects_descriptor_tampering(
    tmp_path: Path,
) -> None:
    docx_path = tmp_path / "ELL_Rubrics.docx"
    build_synthetic_rubric_docx(docx_path)
    rubric = copy.deepcopy(extract_rubric_from_docx(docx_path).rubric)
    assert verify_extracted_against_source(rubric, docx_path) == 30
    rubric["descriptors"]["Vocabulary"]["4"] = "A replaced but normalized descriptor."
    with pytest.raises(RubricExtractionError, match="verification failed"):
        verify_extracted_against_source(rubric, docx_path)


def test_official_rubric_config_matches_canonical_constants_and_documented_hash() -> None:
    config = load_rubric_config()
    assert config["schema_version"] == "aes.rubric_source_config.v1"
    assert config["source"]["filename"] == "ELL_Rubrics.docx"
    assert config["source"]["documented_sha256"] == (
        "0c0ac5dfa6ae89c9c99ffe483c13ea4a57e8152a1472797e1fe361c2c203efdc"
    )
    assert config["expected_criteria_order"] == list(CRITERIA)
    assert config["score_level_keys"] == list(SCORE_LEVEL_KEYS)
    assert config["allowed_scores"] == list(SCORE_GRID)
    assert config["normalization"] == NORMALIZATION
    assert config["layout"]["score_level_order_in_docx"] == ["5", "4", "3", "2", "1"]
    docs_text = Path("docs/04_Dataset_Audit_and_EDA.md").read_text(encoding="utf-8")
    assert config["source"]["documented_sha256"] in docs_text
