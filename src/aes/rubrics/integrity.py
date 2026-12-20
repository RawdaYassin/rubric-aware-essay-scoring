"""Integrity verification and non-sensitive reporting for rubric conditions."""

from __future__ import annotations

from collections import Counter
from typing import Any, Mapping

from aes.canonical_json import canonical_json_sha256
from aes.data.schema import CRITERIA, SCORE_GRID
from aes.rubrics.canonical import SCORE_LEVEL_KEYS, validate_canonical_rubric
from aes.rubrics.conditions import (
    CONDITIONS,
    generate_condition_payloads,
    load_protocol_shuffle_mapping,
    validate_condition_payload,
    validate_shuffle_mapping,
)
from aes.rubrics.errors import RubricValidationError


def _criteria_names(payload: Mapping[str, Any]) -> list[str]:
    return [entry["name"] for entry in payload["criteria"]]


def _descriptor_blocks(payload: Mapping[str, Any]) -> dict[str, dict[str, str]]:
    result: dict[str, dict[str, str]] = {}
    for entry in payload["criteria"]:
        if "descriptors" in entry:
            result[entry["name"]] = dict(entry["descriptors"])
    return result


def _descriptor_count(payload: Mapping[str, Any]) -> int:
    return sum(len(block) for block in _descriptor_blocks(payload).values())


def _descriptor_inventory(payload: Mapping[str, Any]) -> Counter[tuple[str, str]]:
    """Multiset of (score-level, descriptor-text) pairs across all criteria."""
    inventory: Counter[tuple[str, str]] = Counter()
    for block in _descriptor_blocks(payload).values():
        for level in SCORE_LEVEL_KEYS:
            inventory[(level, block[level])] += 1
    return inventory


def _descriptor_text_inventory(payload: Mapping[str, Any]) -> Counter[str]:
    inventory: Counter[str] = Counter()
    for block in _descriptor_blocks(payload).values():
        for level in SCORE_LEVEL_KEYS:
            inventory[block[level]] += 1
    return inventory


def _descriptor_level_associations(
    payload: Mapping[str, Any],
) -> Counter[tuple[str, str]]:
    """Descriptor text -> score level associations, ignoring criterion labels."""
    associations: Counter[tuple[str, str]] = Counter()
    for block in _descriptor_blocks(payload).values():
        for level in SCORE_LEVEL_KEYS:
            associations[(block[level], level)] += 1
    return associations


def _structure_summary(payload: Mapping[str, Any]) -> dict[str, Any]:
    entries = payload["criteria"]
    entry_key_sets = sorted({tuple(sorted(entry)) for entry in entries})
    blocks = _descriptor_blocks(payload)
    return {
        "top_level_keys": sorted(payload),
        "criterion_count": len(entries),
        "criterion_entry_key_sets": [list(keys) for keys in entry_key_sets],
        "descriptor_count": _descriptor_count(payload),
        "descriptors_per_criterion": {
            name: len(blocks.get(name, {})) for name in _criteria_names(payload)
        },
        "descriptor_levels": list(SCORE_LEVEL_KEYS) if blocks else [],
    }


def verify_condition_integrity(
    canonical_rubric: dict[str, Any],
    payloads: Mapping[str, Mapping[str, Any]],
    *,
    mapping: Mapping[str, str] | None = None,
) -> dict[str, bool]:
    """Run all experimental-control integrity checks; raise on any failure."""
    validate_canonical_rubric(canonical_rubric)
    preregistered_mapping = load_protocol_shuffle_mapping()
    if mapping is None:
        validated_mapping = preregistered_mapping
    else:
        validated_mapping = validate_shuffle_mapping(mapping)
    if set(payloads) != set(CONDITIONS):
        raise RubricValidationError(
            f"Expected condition payloads {list(CONDITIONS)}, found {sorted(payloads)}"
        )
    for condition in CONDITIONS:
        validate_condition_payload(
            payloads[condition],
            condition,
            canonical_rubric=canonical_rubric,
            mapping=validated_mapping if condition == "shuffled" else None,
        )

    full = payloads["full"]
    names = payloads["names"]
    shuffled = payloads["shuffled"]
    full_names = _criteria_names(full)
    names_names = _criteria_names(names)
    shuffled_names = _criteria_names(shuffled)
    full_blocks = _descriptor_blocks(full)
    shuffled_blocks = _descriptor_blocks(shuffled)

    regenerated_first = generate_condition_payloads(
        canonical_rubric, mapping=validated_mapping
    )
    regenerated_second = generate_condition_payloads(
        canonical_rubric, mapping=validated_mapping
    )

    checks: dict[str, bool] = {
        "all_conditions_same_criterion_names": (
            full_names == names_names == shuffled_names == list(CRITERIA)
        ),
        "criterion_order_identical": (
            full_names == names_names == shuffled_names
            and full_names == list(CRITERIA)
        ),
        "score_grid_identical": (
            full["score_grid"] == names["score_grid"] == shuffled["score_grid"]
            == list(SCORE_GRID)
        ),
        "full_descriptor_count_is_30": _descriptor_count(full) == 30,
        "shuffled_descriptor_count_is_30": _descriptor_count(shuffled) == 30,
        "names_descriptor_count_is_zero": _descriptor_count(names) == 0,
        "names_contains_no_descriptors": (
            _descriptor_count(names) == 0
            and all(set(entry) == {"name"} for entry in names["criteria"])
        ),
        "full_shuffled_same_descriptor_inventory": (
            _descriptor_inventory(full) == _descriptor_inventory(shuffled)
            and _descriptor_text_inventory(full) == _descriptor_text_inventory(shuffled)
        ),
        "full_shuffled_same_descriptor_level_associations": (
            _descriptor_level_associations(full)
            == _descriptor_level_associations(shuffled)
        ),
        "full_matches_canonical_descriptors": all(
            full_blocks[criterion] == canonical_rubric["descriptors"][criterion]
            for criterion in CRITERIA
        ),
        "shuffled_mapping_is_bijection": (
            sorted(validated_mapping.values()) == sorted(CRITERIA)
            and len(set(validated_mapping.values())) == len(CRITERIA)
        ),
        "shuffled_mapping_has_no_fixed_points": all(
            display != source for display, source in validated_mapping.items()
        ),
        "shuffled_mapping_matches_preregistered_protocol": (
            validated_mapping == preregistered_mapping
        ),
        "shuffled_uses_exact_mapped_source_blocks": all(
            shuffled_blocks[display]
            == canonical_rubric["descriptors"][validated_mapping[display]]
            for display in CRITERIA
        ),
        "shuffled_no_criterion_retains_own_block": all(
            shuffled_blocks[display] != canonical_rubric["descriptors"][display]
            for display in CRITERIA
        ),
        "no_holistic_scoring_criterion": all(
            name != "Overall"
            for name in (*full_names, *names_names, *shuffled_names)
        )
        and all(
            "overall" not in {str(key).casefold() for key in payload}
            for payload in (full, names, shuffled)
        ),
        "generation_is_deterministic": (
            regenerated_first == regenerated_second
            and canonical_json_sha256(regenerated_first)
            == canonical_json_sha256(regenerated_second)
        ),
        "payloads_match_deterministic_regeneration": all(
            payloads[condition] == regenerated_first[condition]
            for condition in CONDITIONS
        ),
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise RubricValidationError(
            "Rubric condition integrity checks failed: " + ", ".join(failed)
        )
    return checks


def build_integrity_report(
    canonical_rubric: dict[str, Any],
    payloads: Mapping[str, Mapping[str, Any]],
    *,
    mapping: Mapping[str, str] | None = None,
    extraction_provenance: dict[str, Any] | None = None,
    template_hashes: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Validate conditions and return a public-safe integrity report."""
    validated_mapping = (
        load_protocol_shuffle_mapping()
        if mapping is None
        else validate_shuffle_mapping(mapping)
    )
    checks = verify_condition_integrity(
        canonical_rubric, payloads, mapping=validated_mapping
    )
    payload_hashes = {
        condition: canonical_json_sha256(payloads[condition])
        for condition in CONDITIONS
    }
    report: dict[str, Any] = {
        "schema_version": "aes.rubric_integrity_report.v1",
        "source": dict(canonical_rubric["source"]),
        "canonical_rubric_json_sha256": canonical_json_sha256(canonical_rubric),
        "criteria_order": list(CRITERIA),
        "score_grid": list(SCORE_GRID),
        "shuffle_mapping_display_to_source": validated_mapping,
        "descriptor_counts": {
            "canonical": 30,
            "full": _descriptor_count(payloads["full"]),
            "names": _descriptor_count(payloads["names"]),
            "shuffled": _descriptor_count(payloads["shuffled"]),
        },
        "condition_payload_sha256": payload_hashes,
        "condition_structures": {
            condition: {
                **_structure_summary(payloads[condition]),
                "payload_sha256": payload_hashes[condition],
            }
            for condition in CONDITIONS
        },
        "checks": checks,
        "all_checks_passed": all(checks.values()),
        "tokenization": {
            "status": "not_assessed",
            "note": (
                "No token-count parity is claimed. Token counts depend on the "
                "actual model tokenizer and must be measured in T04."
            ),
        },
    }
    if extraction_provenance is not None:
        report["extraction_provenance"] = extraction_provenance
    if template_hashes is not None:
        report["template_and_contract_sha256"] = dict(template_hashes)
    return report
