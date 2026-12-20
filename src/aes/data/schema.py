"""Canonical ELLIPSE schemas, score grid and leakage boundaries.

These constants are derived from the verified local corpus and the
methodology documents. They intentionally separate scorer-safe content
(identifier, prompt, essay text) from labels, demographics, lexical features
and bookkeeping metadata.
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Any, Iterable

CRITERIA: tuple[str, ...] = (
    "Cohesion",
    "Syntax",
    "Vocabulary",
    "Phraseology",
    "Grammar",
    "Conventions",
)

# Nine-point ordered grid in 0.5 increments.
SCORE_GRID: tuple[float, ...] = (
    1.0,
    1.5,
    2.0,
    2.5,
    3.0,
    3.5,
    4.0,
    4.5,
    5.0,
)

OVERALL_COLUMN = "Overall"
ID_COLUMN = "text_id_kaggle"
TEXT_COLUMN = "full_text"
PROMPT_COLUMN = "prompt"
SPLIT_COLUMN = "set"

RAW_ID_COLUMN = "text_id_kaggle"
RAW_TEXT_COLUMN = "Text"
RAW_RATER_1_COLUMN = "Rater_1"
RAW_RATER_2_COLUMN = "Rater_2"
RAW_FLAG_COLUMNS: tuple[str, ...] = ("Identifying_Info_1", "Identifying_Info_2")

REQUIRED_FINAL_COLUMNS: tuple[str, ...] = (
    "text_id_kaggle",
    "full_text",
    "gender",
    "grade",
    "race_ethnicity",
    "num_words",
    "num_words2",
    "num_words3",
    "num_sent",
    "num_para",
    "num_word_div_para",
    "MTLD",
    "TTR",
    "Type",
    "Token",
    "task",
    "SES",
    "prompt",
    "Overall",
    "Cohesion",
    "Syntax",
    "Vocabulary",
    "Phraseology",
    "Grammar",
    "Conventions",
    "set",
)

REQUIRED_RAW_COLUMNS: tuple[str, ...] = (
    "Filename",
    "text_id_kaggle",
    "Text",
    "Rater_1",
    "Overall_1",
    "Cohesion_1",
    "Syntax_1",
    "Vocabulary_1",
    "Phraseology_1",
    "Grammar_1",
    "Conventions_1",
    "Identifying_Info_1",
    "Rater_2",
    "Overall_2",
    "Cohesion_2",
    "Syntax_2",
    "Vocabulary_2",
    "Phraseology_2",
    "Grammar_2",
    "Conventions_2",
    "Identifying_Info_2",
)

# Labels: Overall is holistic and separately rated; the six criteria are the
# analytic study outcomes. Overall is NOT an average of the six criteria.
CRITERION_COLUMNS: tuple[str, ...] = CRITERIA
LABEL_COLUMNS: tuple[str, ...] = (OVERALL_COLUMN,) + CRITERIA

DEMOGRAPHIC_COLUMNS: tuple[str, ...] = ("gender", "grade", "race_ethnicity", "SES")
LEXICAL_COLUMNS: tuple[str, ...] = (
    "num_words",
    "num_words2",
    "num_words3",
    "num_sent",
    "num_para",
    "num_word_div_para",
    "MTLD",
    "TTR",
    "Type",
    "Token",
)
METADATA_COLUMNS: tuple[str, ...] = ("task", "set")

# The ONLY columns permitted in any scorer-facing input view/payload.
SCORER_INPUT_COLUMNS: tuple[str, ...] = (ID_COLUMN, PROMPT_COLUMN, TEXT_COLUMN)
FORBIDDEN_SCORER_COLUMNS: tuple[str, ...] = tuple(
    column for column in REQUIRED_FINAL_COLUMNS if column not in SCORER_INPUT_COLUMNS
)

NUMERIC_FINAL_COLUMNS: tuple[str, ...] = LABEL_COLUMNS + LEXICAL_COLUMNS
RAW_CRITERION_SCORE_COLUMNS: tuple[str, ...] = tuple(
    f"{criterion}_{rater}" for criterion in CRITERIA for rater in (1, 2)
)
RAW_OVERALL_SCORE_COLUMNS: tuple[str, ...] = ("Overall_1", "Overall_2")
RAW_SCORE_COLUMNS: tuple[str, ...] = RAW_OVERALL_SCORE_COLUMNS + RAW_CRITERION_SCORE_COLUMNS

# Only the documented missing metadata field is tolerated by the loader and
# surfaced in missingness reports. Any other missing required value fails closed.
NULLABLE_METADATA_COLUMNS: tuple[str, ...] = ("SES",)

# Provenance-derived strata for prospective sampling (Overall holistic score).
PROFICIENCY_STRATA: tuple[tuple[str, float, float], ...] = (
    ("low_1.0_2.5", 1.0, 2.5),
    ("middle_3.0_3.5", 3.0, 3.5),
    ("high_4.0_5.0", 4.0, 5.0),
)

_NORMALIZE_WHITESPACE = re.compile(r"\s+")


def normalize_text_basic(text: str) -> str:
    """Documented basic normalization for duplicate/linkage diagnostics.

    Lowercases the text, strips leading/trailing whitespace and collapses all
    internal whitespace runs (including newlines/tabs) to one ASCII space.
    It does not correct spelling, punctuation or word order. Original essay
    text is never modified or replaced by this diagnostic form.
    """
    if not isinstance(text, str):
        raise TypeError("normalize_text_basic expects a string")
    return _NORMALIZE_WHITESPACE.sub(" ", text.strip().lower())


def normalized_text_sha256(text: str) -> str:
    """SHA-256 of the documented normalized text (UTF-8)."""
    return hashlib.sha256(normalize_text_basic(text).encode("utf-8")).hexdigest()


def essay_text_sha256(text: str) -> str:
    """SHA-256 of exact original essay text encoded as UTF-8."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def text_content_sha256(texts: Iterable[str]) -> str:
    """Order-preserving hash over exact text values.

    Definition: SHA-256 over each text as an 8-byte big-endian UTF-8 byte
    length followed by the UTF-8 bytes, concatenated in row order. This
    catches any parser alteration of original text without storing text.
    """
    digest = hashlib.sha256()
    for text in texts:
        encoded = text.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
    return digest.hexdigest()


def parse_score(value: Any) -> float:
    """Parse a numeric score strictly; raises ValueError if non-numeric."""
    if isinstance(value, bool):
        raise ValueError("boolean is not a score")
    if isinstance(value, (int, float)):
        number = float(value)
    elif isinstance(value, str):
        stripped = value.strip()
        if stripped == "":
            raise ValueError("empty score")
        number = float(stripped)
    else:
        raise ValueError(f"unsupported score value type: {type(value).__name__}")
    if not math.isfinite(number):
        raise ValueError("non-finite score")
    return number


def is_valid_grid_score(value: Any, grid: Iterable[float] = SCORE_GRID) -> bool:
    """Return True iff value lies exactly on the allowed half-point grid."""
    try:
        number = parse_score(value)
    except (ValueError, TypeError):
        return False
    # Allow trivial float parsing differences while rejecting 1.25 etc.
    return any(abs(number - allowed) < 1e-9 for allowed in grid)


def validate_grid_series(values: Iterable[Any], *, allow_missing: bool = False) -> list[tuple[int, Any]]:
    """Return (position, raw value) pairs that violate the grid."""
    invalid: list[tuple[int, Any]] = []
    for position, raw in enumerate(values):
        if allow_missing and (raw is None or (isinstance(raw, str) and raw.strip() == "")):
            continue
        if not is_valid_grid_score(raw):
            invalid.append((position, raw))
    return invalid


def proficiency_stratum(overall: float) -> str:
    """Map a holistic Overall score onto the proposed three-level strata."""
    value = parse_score(overall)
    for label, low, high in PROFICIENCY_STRATA:
        if low <= value <= high:
            return label
    raise ValueError(f"Overall score {overall!r} outside proficiency strata")
