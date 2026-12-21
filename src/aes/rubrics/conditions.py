"""Deterministic generation and validation of controlled rubric conditions.

Conditions:
- ``full``: six criterion names with their own aligned descriptors.
- ``names``: six criterion names in the same order, no descriptors.
- ``shuffled``: six criterion names in the same order, each displaying the
  five-level descriptor block of a preregistered different criterion.

Condition payloads carry no condition label, source-block label, shuffle
mapping, sample/essay identifier or hidden metadata. The shuffled mapping is
read from ``config/protocol.initial.json``; it is never generated at runtime.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from aes.canonical_json import canonical_json_sha256, canonical_json_text
from aes.config import load_protocol
from aes.data.schema import CRITERIA, SCORE_GRID
from aes.rubrics.canonical import (
    SCORE_LEVEL_KEYS,
    normalize_layout_whitespace,
    validate_canonical_rubric,
)
from aes.rubrics.errors import RubricMappingError, RubricValidationError

CONDITIONS: tuple[str, ...] = ("full", "names", "shuffled")
CONDITION_PAYLOAD_SCHEMA_VERSION = "aes.rubric_condition_payload.v1"

# Public, non-sensitive bindings for the official verified rubric/conditions.
# The descriptor text remains private; these hashes bind each condition to its
# verified canonical payload and were recorded by the T02 integrity report.
OFFICIAL_CANONICAL_RUBRIC_SHA256 = (
    "889e17b7d8710d4b96f82169c719ef87bf7a12108656d780dafc9cd6c9cd977b"
)
OFFICIAL_CONDITION_PAYLOAD_SHA256: dict[str, str] = {
    "full": "9d5344bebdbd6a0caf3ed53a6a3e0f7e01680b885b554911d1b5f8eec432f2d1",
    "names": "55099b61ce9ad0236022e84d00e5efd0d661f02c3b9b79eff75c1af0602f46e8",
    "shuffled": "021a3241bcaba8c02cf0ec345c0b7285408cf6acd6fac29a6b548a5456ee26d9",
}

# Verified condition -> payload SHA-256 bindings available to the prompt
# builder. Official bindings are always present; synthetic/test generations are
# added only after canonical-rubric and preregistered-mapping validation.
_VERIFIED_CONDITION_PAYLOAD_HASHES: dict[str, set[str]] = {
    condition: {OFFICIAL_CONDITION_PAYLOAD_SHA256[condition]}
    for condition in CONDITIONS
}


def validate_shuffle_mapping(mapping: Any) -> dict[str, str]:
    """Validate a display-to-source criterion derangement mapping."""
    if not isinstance(mapping, Mapping):
        raise RubricMappingError("Shuffle mapping must be a JSON object")
    if set(mapping) != set(CRITERIA):
        missing = [criterion for criterion in CRITERIA if criterion not in mapping]
        unexpected = sorted(set(mapping) - set(CRITERIA))
        raise RubricMappingError(
            f"Shuffle mapping keys mismatch (missing={missing}, unexpected={unexpected})"
        )
    ordered: dict[str, str] = {}
    for display in CRITERIA:
        source = mapping[display]
        if not isinstance(source, str) or source not in CRITERIA:
            raise RubricMappingError(
                f"Shuffle mapping for {display!r} has invalid source block {source!r}"
            )
        if source == display:
            raise RubricMappingError(
                f"Shuffle mapping retains fixed point for {display!r}"
            )
        ordered[display] = source
    if sorted(ordered.values()) != sorted(CRITERIA):
        raise RubricMappingError(
            "Shuffle mapping must be a bijection over the six analytic criteria; "
            f"source blocks observed: {list(ordered.values())}"
        )
    return ordered


def load_protocol_shuffle_mapping(
    protocol_path: str | Path | None = None,
) -> dict[str, str]:
    """Read the preregistered display->source mapping from the protocol config."""
    protocol = load_protocol(protocol_path)
    try:
        mapping = protocol["shuffle_mapping_display_to_source"]
    except KeyError as exc:
        raise RubricMappingError(
            "Protocol configuration is missing shuffle_mapping_display_to_source"
        ) from exc
    return validate_shuffle_mapping(mapping)


def _descriptor_block(rubric: dict[str, Any], source: str) -> dict[str, str]:
    return {
        level: rubric["descriptors"][source][level]
        for level in SCORE_LEVEL_KEYS
    }


def _entry_levels(entry: Mapping[str, Any], condition: str, index: int) -> dict[str, str]:
    criterion = entry.get("name")
    if condition == "names":
        if set(entry) != {"name"}:
            raise RubricValidationError(
                f"names condition criterion {index} must contain only 'name', "
                f"found keys {sorted(entry)}"
            )
        return {}
    if set(entry) != {"name", "descriptors"}:
        raise RubricValidationError(
            f"{condition} condition criterion {index} must contain only "
            f"'name' and 'descriptors', found keys {sorted(entry)}"
        )
    descriptors = entry["descriptors"]
    if not isinstance(descriptors, Mapping):
        raise RubricValidationError(
            f"{condition} condition criterion {criterion!r} descriptors must be an object"
        )
    if set(descriptors) != set(SCORE_LEVEL_KEYS):
        missing = [level for level in SCORE_LEVEL_KEYS if level not in descriptors]
        extra = sorted(set(descriptors) - set(SCORE_LEVEL_KEYS))
        raise RubricValidationError(
            f"{condition} condition criterion {criterion!r} must contain exactly "
            f"levels 1-5 (missing={missing}, extra={extra})"
        )
    validated: dict[str, str] = {}
    for level in SCORE_LEVEL_KEYS:
        value = descriptors[level]
        if not isinstance(value, str) or not value.strip():
            raise RubricValidationError(
                f"Missing or non-string descriptor for {criterion!r} at level {level} "
                f"in {condition} condition"
            )
        if value != normalize_layout_whitespace(value):
            raise RubricValidationError(
                f"Descriptor for {criterion!r} at level {level} in {condition} "
                "condition is not layout-normalized"
            )
        validated[level] = value
    return validated


def condition_payload_sha256(payload: Mapping[str, Any]) -> str:
    """Return the canonical JSON SHA-256 binding for a condition payload."""
    if not isinstance(payload, Mapping):
        raise RubricValidationError("Condition payload must be a JSON object")
    return canonical_json_sha256(dict(payload))


def validate_condition_payload(
    payload: Any,
    condition: str,
    *,
    canonical_rubric: dict[str, Any] | None = None,
    mapping: Mapping[str, str] | None = None,
    expected_payload_sha256: str | None = None,
) -> None:
    """Strictly validate one model-facing rubric condition payload."""
    from collections.abc import Mapping as MappingABC

    if condition not in CONDITIONS:
        raise RubricValidationError(
            f"Unknown experimental condition {condition!r}; expected one of {CONDITIONS}"
        )
    if not isinstance(payload, MappingABC):
        raise RubricValidationError("Condition payload must be a JSON object")
    expected_top_keys = {"schema_version", "score_grid", "criteria"}
    if set(payload) != expected_top_keys:
        missing = sorted(expected_top_keys - set(payload))
        extra = sorted(set(payload) - expected_top_keys)
        raise RubricValidationError(
            f"Condition payload top-level keys mismatch (missing={missing}, extra={extra})"
        )
    if payload["schema_version"] != CONDITION_PAYLOAD_SCHEMA_VERSION:
        raise RubricValidationError(
            f"Unexpected condition payload schema_version: {payload['schema_version']!r}"
        )
    if payload["score_grid"] != list(SCORE_GRID):
        raise RubricValidationError(
            "Condition payload score_grid must equal the canonical 9-point grid"
        )
    entries = payload["criteria"]
    if not isinstance(entries, list) or len(entries) != len(CRITERIA):
        raise RubricValidationError(
            f"{condition} condition must contain exactly six criterion entries"
        )
    names: list[str] = []
    blocks: dict[str, dict[str, str]] = {}
    for index, entry in enumerate(entries):
        if not isinstance(entry, MappingABC):
            raise RubricValidationError(
                f"{condition} condition criterion entry {index} must be an object"
            )
        name = entry.get("name")
        if not isinstance(name, str):
            raise RubricValidationError(
                f"{condition} condition criterion entry {index} has invalid name"
            )
        if name == "Overall":
            raise RubricValidationError(
                "Holistic Overall criterion is forbidden in experimental condition payloads"
            )
        names.append(name)
        blocks[name] = _entry_levels(entry, condition, index)
    if names != list(CRITERIA):
        missing = [criterion for criterion in CRITERIA if criterion not in names]
        unexpected = [name for name in names if name not in CRITERIA]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        raise RubricValidationError(
            f"{condition} condition criterion names/order invalid "
            f"(missing={missing}, unexpected={unexpected}, duplicates={duplicates})"
        )
    if condition == "names" and any(blocks.values()):
        raise RubricValidationError("names condition must not contain descriptors")

    if canonical_rubric is not None:
        validate_canonical_rubric(canonical_rubric)
        if condition == "full":
            for criterion in CRITERIA:
                if blocks[criterion] != canonical_rubric["descriptors"][criterion]:
                    raise RubricValidationError(
                        f"full condition descriptors for {criterion!r} do not match canonical rubric"
                    )
        elif condition == "shuffled":
            if mapping is None:
                raise RubricValidationError(
                    "Validated shuffled payload requires the preregistered mapping"
                )
            validated_mapping = validate_shuffle_mapping(mapping)
            for display in CRITERIA:
                source = validated_mapping[display]
                if blocks[display] != canonical_rubric["descriptors"][source]:
                    raise RubricValidationError(
                        f"shuffled condition block for {display!r} does not match "
                        f"mapped canonical source {source!r}"
                    )

    if expected_payload_sha256 is not None:
        actual_payload_sha256 = condition_payload_sha256(payload)
        if actual_payload_sha256 != expected_payload_sha256:
            raise RubricValidationError(
                f"{condition} condition payload SHA-256 mismatch: expected "
                f"{expected_payload_sha256}, got {actual_payload_sha256}"
            )


def generate_condition_payloads(
    canonical_rubric: dict[str, Any],
    *,
    mapping: Mapping[str, str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Deterministically generate full, names and shuffled condition payloads."""
    validate_canonical_rubric(canonical_rubric)
    validated_mapping = (
        load_protocol_shuffle_mapping()
        if mapping is None
        else validate_shuffle_mapping(mapping)
    )
    score_grid = list(SCORE_GRID)

    full_payload = {
        "schema_version": CONDITION_PAYLOAD_SCHEMA_VERSION,
        "score_grid": score_grid,
        "criteria": [
            {"name": criterion, "descriptors": _descriptor_block(canonical_rubric, criterion)}
            for criterion in CRITERIA
        ],
    }
    names_payload = {
        "schema_version": CONDITION_PAYLOAD_SCHEMA_VERSION,
        "score_grid": score_grid,
        "criteria": [{"name": criterion} for criterion in CRITERIA],
    }
    shuffled_payload = {
        "schema_version": CONDITION_PAYLOAD_SCHEMA_VERSION,
        "score_grid": score_grid,
        "criteria": [
            {
                "name": display,
                "descriptors": _descriptor_block(
                    canonical_rubric, validated_mapping[display]
                ),
            }
            for display in CRITERIA
        ],
    }
    payloads = {
        "full": full_payload,
        "names": names_payload,
        "shuffled": shuffled_payload,
    }
    for condition, payload in payloads.items():
        validate_condition_payload(
            payload,
            condition,
            canonical_rubric=canonical_rubric,
            mapping=validated_mapping if condition == "shuffled" else None,
        )
    if validated_mapping == load_protocol_shuffle_mapping():
        for condition, payload in payloads.items():
            _VERIFIED_CONDITION_PAYLOAD_HASHES[condition].add(
                condition_payload_sha256(payload)
            )
    return payloads


def register_verified_condition_payloads(
    canonical_rubric: dict[str, Any],
    payloads: Mapping[str, Mapping[str, Any]],
    *,
    mapping: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Validate and bind a complete condition set to its verified SHA-256s.

    The canonical rubric, the preregistered shuffle mapping and every payload
    are validated; each condition must exactly match deterministic regeneration
    from the canonical rubric before its payload hash is bound.
    """
    validate_canonical_rubric(canonical_rubric)
    preregistered_mapping = load_protocol_shuffle_mapping()
    validated_mapping = (
        preregistered_mapping
        if mapping is None
        else validate_shuffle_mapping(mapping)
    )
    if validated_mapping != preregistered_mapping:
        raise RubricMappingError(
            "Shuffle mapping does not match the preregistered protocol mapping"
        )
    if set(payloads) != set(CONDITIONS):
        raise RubricValidationError(
            f"Expected condition payloads {list(CONDITIONS)}, found {sorted(payloads)}"
        )
    generated = generate_condition_payloads(
        canonical_rubric, mapping=validated_mapping
    )
    hashes: dict[str, str] = {}
    for condition in CONDITIONS:
        validate_condition_payload(
            payloads[condition],
            condition,
            canonical_rubric=canonical_rubric,
            mapping=validated_mapping if condition == "shuffled" else None,
        )
        if payloads[condition] != generated[condition]:
            raise RubricValidationError(
                f"{condition} condition payload does not match deterministic "
                "regeneration from the verified canonical rubric"
            )
        actual_hash = condition_payload_sha256(payloads[condition])
        expected_hash = condition_payload_sha256(generated[condition])
        if actual_hash != expected_hash:
            raise RubricValidationError(
                f"{condition} condition payload SHA-256 mismatch: expected "
                f"{expected_hash}, got {actual_hash}"
            )
        hashes[condition] = actual_hash
        _VERIFIED_CONDITION_PAYLOAD_HASHES[condition].add(actual_hash)
    return hashes


def verify_condition_payload_binding(
    payload: Mapping[str, Any],
    condition: str,
    *,
    canonical_rubric: dict[str, Any],
    mapping: Mapping[str, str] | None = None,
    expected_payload_sha256: str | None = None,
    expected_canonical_rubric_sha256: str | None = None,
) -> str:
    """Verify canonical rubric, mapping and expected/actual payload hashes."""
    if condition not in CONDITIONS:
        raise RubricValidationError(
            f"Unknown experimental condition {condition!r}; expected one of {CONDITIONS}"
        )
    validate_canonical_rubric(canonical_rubric)
    actual_rubric_hash = canonical_json_sha256(canonical_rubric)
    if (
        expected_canonical_rubric_sha256 is not None
        and actual_rubric_hash != expected_canonical_rubric_sha256
    ):
        raise RubricValidationError(
            "Canonical rubric SHA-256 mismatch: expected "
            f"{expected_canonical_rubric_sha256}, got {actual_rubric_hash}"
        )
    preregistered_mapping = load_protocol_shuffle_mapping()
    validated_mapping = (
        preregistered_mapping
        if mapping is None
        else validate_shuffle_mapping(mapping)
    )
    if validated_mapping != preregistered_mapping:
        raise RubricMappingError(
            "Shuffle mapping does not match the preregistered protocol mapping"
        )
    generated = generate_condition_payloads(
        canonical_rubric, mapping=validated_mapping
    )
    expected_generated_hash = condition_payload_sha256(generated[condition])
    validate_condition_payload(
        payload,
        condition,
        canonical_rubric=canonical_rubric,
        mapping=validated_mapping if condition == "shuffled" else None,
        expected_payload_sha256=expected_generated_hash,
    )
    actual_hash = condition_payload_sha256(payload)
    if payload != generated[condition] or actual_hash != expected_generated_hash:
        raise RubricValidationError(
            f"{condition} condition payload does not match verified regeneration"
        )
    if (
        expected_payload_sha256 is not None
        and actual_hash != expected_payload_sha256
    ):
        raise RubricValidationError(
            f"{condition} condition payload SHA-256 mismatch: expected "
            f"{expected_payload_sha256}, got {actual_hash}"
        )
    _VERIFIED_CONDITION_PAYLOAD_HASHES[condition].add(actual_hash)
    return actual_hash


def verify_registered_condition_payload(
    payload: Mapping[str, Any],
    condition: str,
) -> str:
    """Require the payload hash to be bound to the requested condition."""
    if condition not in CONDITIONS:
        raise RubricValidationError(
            f"Unknown experimental condition {condition!r}; expected one of {CONDITIONS}"
        )
    actual_hash = condition_payload_sha256(payload)
    if actual_hash not in _VERIFIED_CONDITION_PAYLOAD_HASHES[condition]:
        raise RubricValidationError(
            f"{condition} condition payload SHA-256 {actual_hash} is not bound "
            "to a verified payload for this experimental condition"
        )
    return actual_hash


def serialize_condition_payload(payload: dict[str, Any]) -> str:
    """Return canonical JSON text for a validated condition payload."""
    return canonical_json_text(payload)
