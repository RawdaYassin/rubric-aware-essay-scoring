"""Synthetic tests for controlled rubric conditions and integrity checks."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest

from aes.canonical_json import canonical_json_bytes, canonical_json_sha256, canonical_json_text
from aes.data.schema import CRITERIA, SCORE_GRID
from aes.rubrics.canonical import SCORE_LEVEL_KEYS
from aes.rubrics.conditions import (
    CONDITIONS,
    generate_condition_payloads,
    load_protocol_shuffle_mapping,
    validate_condition_payload,
    validate_shuffle_mapping,
)
from aes.rubrics.errors import RubricMappingError, RubricValidationError
from aes.rubrics.extraction import extract_rubric_from_docx, extraction_provenance
from aes.rubrics.integrity import build_integrity_report, verify_condition_integrity
from rubric_docx import build_synthetic_rubric_docx


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def synthetic_rubric(tmp_path: Path) -> dict:
    docx_path = tmp_path / "ELL_Rubrics.docx"
    build_synthetic_rubric_docx(docx_path)
    extraction = extract_rubric_from_docx(
        docx_path, expected_sha256=_sha256(docx_path)
    )
    return extraction.rubric


def test_exact_preregistered_mapping_and_condition_contents(
    synthetic_rubric: dict,
) -> None:
    mapping = load_protocol_shuffle_mapping()
    assert mapping == {
        "Cohesion": "Vocabulary",
        "Syntax": "Cohesion",
        "Vocabulary": "Phraseology",
        "Phraseology": "Conventions",
        "Grammar": "Syntax",
        "Conventions": "Grammar",
    }
    assert list(mapping) == list(CRITERIA)
    assert all(display != source for display, source in mapping.items())

    payloads = generate_condition_payloads(synthetic_rubric, mapping=mapping)
    assert set(payloads) == set(CONDITIONS)
    assert list(payloads) == ["full", "names", "shuffled"]

    for condition in CONDITIONS:
        payload = payloads[condition]
        assert payload["schema_version"] == "aes.rubric_condition_payload.v1"
        assert payload["score_grid"] == list(SCORE_GRID)
        assert [entry["name"] for entry in payload["criteria"]] == list(CRITERIA)
        assert "Overall" not in json.dumps(payload)

    full_by_name = {entry["name"]: entry for entry in payloads["full"]["criteria"]}
    names_by_name = {entry["name"]: entry for entry in payloads["names"]["criteria"]}
    shuffled_by_name = {
        entry["name"]: entry for entry in payloads["shuffled"]["criteria"]
    }
    for criterion in CRITERIA:
        assert full_by_name[criterion]["descriptors"] == (
            synthetic_rubric["descriptors"][criterion]
        )
        assert set(names_by_name[criterion]) == {"name"}
        assert "descriptors" not in names_by_name[criterion]

        source = mapping[criterion]
        expected_block = synthetic_rubric["descriptors"][source]
        assert shuffled_by_name[criterion]["descriptors"] == expected_block
        assert shuffled_by_name[criterion]["descriptors"] != (
            synthetic_rubric["descriptors"][criterion]
        )
        assert list(shuffled_by_name[criterion]["descriptors"]) == list(SCORE_LEVEL_KEYS)
        # Embedded criterion terms and level associations are preserved verbatim.
        for level in SCORE_LEVEL_KEYS:
            assert shuffled_by_name[criterion]["descriptors"][level] == (
                expected_block[level]
            )
            assert source in expected_block[level]

    full_blocks = [
        (entry["descriptors"]["1"], entry["descriptors"]["5"])
        for entry in payloads["full"]["criteria"]
    ]
    shuffled_blocks = [
        (entry["descriptors"]["1"], entry["descriptors"]["5"])
        for entry in payloads["shuffled"]["criteria"]
    ]
    assert sorted(full_blocks) == sorted(shuffled_blocks)


def test_generation_is_deterministic_and_hashes_are_stable(synthetic_rubric: dict) -> None:
    mapping = load_protocol_shuffle_mapping()
    first = generate_condition_payloads(synthetic_rubric, mapping=mapping)
    second = generate_condition_payloads(synthetic_rubric, mapping=mapping)
    assert first == second
    for condition in CONDITIONS:
        assert canonical_json_bytes(first[condition]) == canonical_json_bytes(
            second[condition]
        )
        assert canonical_json_sha256(first[condition]) == canonical_json_sha256(
            second[condition]
        )
        # Canonical JSON hash is invariant to in-memory dict insertion order.
        original = first[condition]
        reversed_payload = {
            key: original[key] for key in reversed(list(original))
        }
        assert canonical_json_sha256(reversed_payload) == canonical_json_sha256(
            first[condition]
        )
        assert canonical_json_text(first[condition]) == canonical_json_text(
            second[condition]
        )
    assert len({canonical_json_sha256(first[c]) for c in CONDITIONS}) == 3


def test_integrity_report_checks_counts_hashes_and_omits_descriptors(
    tmp_path: Path,
) -> None:
    docx_path = tmp_path / "ELL_Rubrics.docx"
    build_synthetic_rubric_docx(docx_path)
    extraction = extract_rubric_from_docx(
        docx_path, expected_sha256=_sha256(docx_path)
    )
    mapping = load_protocol_shuffle_mapping()
    payloads = generate_condition_payloads(extraction.rubric, mapping=mapping)
    report = build_integrity_report(
        extraction.rubric,
        payloads,
        mapping=mapping,
        extraction_provenance=extraction_provenance(extraction),
    )

    assert report["all_checks_passed"] is True
    assert all(report["checks"].values())
    assert report["descriptor_counts"] == {
        "canonical": 30,
        "full": 30,
        "names": 0,
        "shuffled": 30,
    }
    assert report["shuffle_mapping_display_to_source"] == mapping
    assert report["canonical_rubric_json_sha256"] == canonical_json_sha256(
        extraction.rubric
    )
    assert report["condition_payload_sha256"] == {
        condition: canonical_json_sha256(payloads[condition])
        for condition in CONDITIONS
    }
    assert report["condition_structures"]["full"]["descriptor_count"] == 30
    assert report["condition_structures"]["names"]["descriptor_count"] == 0
    assert report["condition_structures"]["shuffled"]["descriptor_count"] == 30
    assert report["condition_structures"]["names"]["descriptor_levels"] == []
    assert report["tokenization"]["status"] == "not_assessed"
    assert report["extraction_provenance"]["descriptor_counts"]["verified_against_source"] == 30

    serialized = canonical_json_text(report)
    for criterion in CRITERIA:
        for level in SCORE_LEVEL_KEYS:
            descriptor = extraction.rubric["descriptors"][criterion][level]
            assert descriptor not in serialized
    assert "MUST_NOT_APPEAR" not in serialized
    assert "GLOSSARY_SENTINEL" not in serialized
    assert "Overall" not in canonical_json_text(report["condition_structures"])
    assert report["checks"]["no_holistic_scoring_criterion"] is True


def test_integrity_checks_reject_payload_mutations(synthetic_rubric: dict) -> None:
    mapping = load_protocol_shuffle_mapping()
    payloads = generate_condition_payloads(synthetic_rubric, mapping=mapping)

    tampered_full = copy.deepcopy(payloads)
    tampered_full["full"]["criteria"][0]["descriptors"]["3"] += " altered"
    with pytest.raises(RubricValidationError):
        verify_condition_integrity(synthetic_rubric, tampered_full, mapping=mapping)

    own_block_shuffled = copy.deepcopy(payloads)
    own_block_shuffled["shuffled"]["criteria"][0]["descriptors"] = copy.deepcopy(
        synthetic_rubric["descriptors"]["Cohesion"]
    )
    with pytest.raises(RubricValidationError):
        verify_condition_integrity(synthetic_rubric, own_block_shuffled, mapping=mapping)

    names_with_descriptors = copy.deepcopy(payloads)
    names_with_descriptors["names"]["criteria"][0]["descriptors"] = copy.deepcopy(
        synthetic_rubric["descriptors"]["Cohesion"]
    )
    with pytest.raises(RubricValidationError):
        verify_condition_integrity(
            synthetic_rubric, names_with_descriptors, mapping=mapping
        )

    wrong_count = copy.deepcopy(payloads)
    wrong_count["shuffled"]["criteria"].pop()
    with pytest.raises(RubricValidationError):
        verify_condition_integrity(synthetic_rubric, wrong_count, mapping=mapping)

    missing_payload = {"full": payloads["full"], "names": payloads["names"]}
    with pytest.raises(RubricValidationError):
        verify_condition_integrity(synthetic_rubric, missing_payload, mapping=mapping)


def test_condition_payload_validator_rejects_hidden_metadata_and_bad_structure(
    synthetic_rubric: dict,
) -> None:
    mapping = load_protocol_shuffle_mapping()
    payloads = generate_condition_payloads(synthetic_rubric, mapping=mapping)

    with_condition = copy.deepcopy(payloads["full"])
    with_condition["condition"] = "full"
    with pytest.raises(RubricValidationError, match="top-level keys"):
        validate_condition_payload(with_condition, "full")

    with_mapping = copy.deepcopy(payloads["shuffled"])
    with_mapping["mapping"] = mapping
    with pytest.raises(RubricValidationError, match="top-level keys"):
        validate_condition_payload(with_mapping, "shuffled")

    criterion_source = copy.deepcopy(payloads["shuffled"])
    criterion_source["criteria"][0]["source"] = "Vocabulary"
    with pytest.raises(RubricValidationError, match="only 'name' and 'descriptors'"):
        validate_condition_payload(criterion_source, "shuffled")

    names_extra = copy.deepcopy(payloads["names"])
    names_extra["criteria"][0]["descriptors"] = {}
    with pytest.raises(RubricValidationError, match="only 'name'"):
        validate_condition_payload(names_extra, "names")

    overall_payload = copy.deepcopy(payloads["full"])
    overall_payload["criteria"][0]["name"] = "Overall"
    with pytest.raises(RubricValidationError, match="Overall"):
        validate_condition_payload(overall_payload, "full")

    wrong_grid = copy.deepcopy(payloads["full"])
    wrong_grid["score_grid"] = [1.0, 2.0, 3.0, 4.0, 5.0]
    with pytest.raises(RubricValidationError, match="score_grid"):
        validate_condition_payload(wrong_grid, "full")

    missing_level = copy.deepcopy(payloads["full"])
    del missing_level["criteria"][0]["descriptors"]["2"]
    with pytest.raises(RubricValidationError, match="levels 1-5"):
        validate_condition_payload(missing_level, "full")

    unnormalized = copy.deepcopy(payloads["full"])
    unnormalized["criteria"][0]["descriptors"]["1"] += "  extra"
    with pytest.raises(RubricValidationError, match="not layout-normalized"):
        validate_condition_payload(unnormalized, "full")

    with pytest.raises(RubricValidationError, match="Unknown experimental condition"):
        validate_condition_payload(payloads["full"], "other")


def test_mapping_validation_rejects_non_derangements(synthetic_rubric: dict) -> None:
    good = load_protocol_shuffle_mapping()
    fixed = dict(good)
    fixed["Cohesion"] = "Cohesion"
    with pytest.raises(RubricMappingError, match="fixed point"):
        validate_shuffle_mapping(fixed)

    duplicate = dict(good)
    duplicate["Syntax"] = duplicate["Cohesion"]
    with pytest.raises(RubricMappingError, match="bijection"):
        validate_shuffle_mapping(duplicate)

    missing = dict(good)
    del missing["Grammar"]
    with pytest.raises(RubricMappingError, match="keys mismatch"):
        validate_shuffle_mapping(missing)

    unknown_source = dict(good)
    unknown_source["Grammar"] = "Overall"
    with pytest.raises(RubricMappingError, match="invalid source block"):
        validate_shuffle_mapping(unknown_source)

    alternate = {
        "Cohesion": "Syntax",
        "Syntax": "Cohesion",
        "Vocabulary": "Grammar",
        "Phraseology": "Conventions",
        "Grammar": "Vocabulary",
        "Conventions": "Phraseology",
    }
    validate_shuffle_mapping(alternate)
    alternate_payloads = generate_condition_payloads(
        synthetic_rubric, mapping=alternate
    )
    assert alternate_payloads["shuffled"]["criteria"][0]["descriptors"] == (
        synthetic_rubric["descriptors"]["Syntax"]
    )
    with pytest.raises(RubricValidationError, match="preregistered"):
        verify_condition_integrity(
            synthetic_rubric, alternate_payloads, mapping=alternate
        )
