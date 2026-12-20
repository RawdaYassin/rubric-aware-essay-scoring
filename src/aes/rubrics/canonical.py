"""Canonical rubric representation, validation and layout normalization.

The canonical rubric contains exactly the six analytic ELLIPSE criteria, the
nine-point score grid and the five ordered score-level descriptors per
criterion (30 descriptor cells total). Holistic ``Overall`` and supplementary
glossary text are excluded from every arm.
"""

from __future__ import annotations

import re
from typing import Any

from aes.data.schema import CRITERIA, OVERALL_COLUMN, SCORE_GRID

CANONICAL_RUBRIC_SCHEMA_VERSION = "aes.canonical_rubric.v1"
SCORE_LEVEL_KEYS: tuple[str, ...] = ("1", "2", "3", "4", "5")
DOCX_SCORE_LEVEL_ORDER: tuple[str, ...] = ("5", "4", "3", "2", "1")

# Documented layout-only whitespace normalization. No spelling, punctuation,
# capitalization, wording or embedded-criterion-term edits are permitted.
NORMALIZATION: dict[str, str] = {
    "scope": "descriptor_cell_text_only",
    "paragraph_join": "single_ascii_space",
    "whitespace": "collapse_whitespace_runs_to_single_ascii_space_and_strip_ends",
    "content_edits": "none",
    "notes": (
        "Source wording, typos, punctuation, capitalization and embedded "
        "criterion terms are preserved; no spelling or grammar corrections."
    ),
}

_WHITESPACE_RUN = re.compile(r"\s+")


def normalize_layout_whitespace(text: str) -> str:
    """Collapse layout whitespace to single ASCII spaces and strip ends.

    This is the only transformation applied to descriptor cell text. It does
    not correct spelling, punctuation, capitalization or wording.
    """
    if not isinstance(text, str):
        raise TypeError("normalize_layout_whitespace expects a string")
    return _WHITESPACE_RUN.sub(" ", text).strip()


def descriptor_count(rubric: dict[str, Any]) -> int:
    """Return total number of non-empty descriptor cells in a canonical rubric."""
    descriptors = rubric.get("descriptors", {})
    if not isinstance(descriptors, dict):
        return 0
    return sum(
        len(levels)
        for levels in descriptors.values()
        if isinstance(levels, dict)
    )


def validate_canonical_rubric(rubric: Any) -> None:
    """Validate a canonical rubric strictly; fail closed on any deviation."""
    from aes.rubrics.errors import RubricValidationError

    if not isinstance(rubric, dict):
        raise RubricValidationError("Canonical rubric must be a JSON object")
    expected_top_keys = {
        "schema_version",
        "source",
        "criteria_order",
        "score_levels",
        "allowed_scores",
        "descriptors",
        "normalization",
    }
    actual_top_keys = set(rubric)
    missing = sorted(expected_top_keys - actual_top_keys)
    extra = sorted(actual_top_keys - expected_top_keys)
    if missing or extra:
        raise RubricValidationError(
            f"Canonical rubric top-level keys mismatch (missing={missing}, extra={extra})"
        )
    if rubric["schema_version"] != CANONICAL_RUBRIC_SCHEMA_VERSION:
        raise RubricValidationError(
            f"Unexpected canonical rubric schema_version: {rubric['schema_version']!r}"
        )

    source = rubric["source"]
    if not isinstance(source, dict) or set(source) != {"filename", "sha256"}:
        raise RubricValidationError("Canonical rubric source must contain filename and sha256")
    if not isinstance(source["filename"], str) or not source["filename"].strip():
        raise RubricValidationError("Canonical rubric source filename must be non-empty")
    source_hash = source["sha256"]
    if not isinstance(source_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", source_hash):
        raise RubricValidationError("Canonical rubric source sha256 must be lowercase hex SHA-256")

    if rubric["criteria_order"] != list(CRITERIA):
        raise RubricValidationError(
            "Canonical rubric criteria_order must match the six canonical analytic criteria"
        )
    if rubric["score_levels"] != list(SCORE_LEVEL_KEYS):
        raise RubricValidationError("Canonical rubric score_levels must be ['1','2','3','4','5']")
    if rubric["allowed_scores"] != list(SCORE_GRID):
        raise RubricValidationError("Canonical rubric allowed_scores must match the 9-point grid")
    if rubric["normalization"] != NORMALIZATION:
        raise RubricValidationError("Canonical rubric normalization policy is not canonical")

    descriptors = rubric["descriptors"]
    if not isinstance(descriptors, dict):
        raise RubricValidationError("Canonical rubric descriptors must be an object")
    descriptor_keys = set(descriptors)
    if OVERALL_COLUMN in descriptor_keys:
        raise RubricValidationError("Holistic Overall criterion is forbidden in canonical rubric")
    if descriptor_keys != set(CRITERIA):
        missing_criteria = [c for c in CRITERIA if c not in descriptor_keys]
        extra_criteria = sorted(descriptor_keys - set(CRITERIA))
        raise RubricValidationError(
            "Canonical rubric criteria keys mismatch "
            f"(missing={missing_criteria}, extra={extra_criteria})"
        )

    for criterion in CRITERIA:
        levels = descriptors[criterion]
        if not isinstance(levels, dict):
            raise RubricValidationError(f"Descriptors for {criterion!r} must be an object")
        if set(levels) != set(SCORE_LEVEL_KEYS):
            missing_levels = [k for k in SCORE_LEVEL_KEYS if k not in levels]
            extra_levels = sorted(set(levels) - set(SCORE_LEVEL_KEYS))
            raise RubricValidationError(
                f"Descriptors for {criterion!r} must contain exactly levels 1-5 "
                f"(missing={missing_levels}, extra={extra_levels})"
            )
        for level in SCORE_LEVEL_KEYS:
            value = levels[level]
            if not isinstance(value, str) or not value.strip():
                raise RubricValidationError(
                    f"Missing or non-string descriptor for {criterion!r} at level {level}"
                )
            if value != normalize_layout_whitespace(value):
                raise RubricValidationError(
                    f"Descriptor for {criterion!r} at level {level} is not normalized"
                )

    if descriptor_count(rubric) != len(CRITERIA) * len(SCORE_LEVEL_KEYS):
        raise RubricValidationError("Canonical rubric does not contain exactly 30 descriptors")
