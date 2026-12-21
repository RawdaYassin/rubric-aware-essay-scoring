"""Deterministic parsing and validation of model scorer responses.

No repair, coercion, rounding, clamping or hallucinated correction is applied.
A single JSON object is accepted either as the whole response (surrounding
whitespace allowed) or wrapped in one Markdown code fence. Any other prose,
multiple JSON values, duplicate JSON keys, non-finite numbers, missing fields,
off-grid scores, invalid confidence/justification or non-verbatim quotes are
recorded as deterministic failures.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping as MappingABC
from typing import Any

from aes.data.schema import CRITERIA, SCORE_GRID, normalize_text_basic
from aes.scoring.result import (
    CriterionResult,
    Failure,
    FailureCode,
    QuoteCheck,
    ScoringResult,
    make_failure,
)

_REQUIRED_TOP_LEVEL_KEYS = frozenset({"criteria"})
_REQUIRED_CRITERION_KEYS = frozenset(
    {"score", "confidence", "justification", "quotes"}
)
_FENCE_PATTERN = re.compile(
    r"^```(?:json)?[ \t]*(?:\r?\n)?(?P<body>.*?)(?:\r?\n)?[ \t]*```$",
    flags=re.DOTALL | re.IGNORECASE,
)


class _DuplicateJSONKeyError(ValueError):
    """Internal sentinel for duplicate keys in a model JSON object."""


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise _DuplicateJSONKeyError(key)
        result[key] = value
    return result


def _reject_nonfinite_constant(value: str) -> Any:
    raise ValueError(f"non-finite JSON constant {value!r}")


def _extract_json_object(
    response_text: str,
) -> tuple[dict[str, Any] | None, str, list[Failure]]:
    if not isinstance(response_text, str):
        raise TypeError("response_text must be a string")
    stripped = response_text.strip()
    if stripped == "":
        return (
            None,
            "none",
            [
                make_failure(
                    FailureCode.EMPTY_RESPONSE,
                    "Scorer response is empty",
                )
            ],
        )
    method = "raw_json"
    candidate = stripped
    if stripped.startswith("```"):
        match = _FENCE_PATTERN.fullmatch(stripped)
        if match is None:
            return (
                None,
                "none",
                [
                    make_failure(
                        FailureCode.MALFORMED_JSON,
                        "Response fence is malformed or contains extra text",
                    )
                ],
            )
        candidate = match.group("body").strip()
        method = "fenced_json"
    try:
        parsed = json.loads(
            candidate,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_nonfinite_constant,
        )
    except _DuplicateJSONKeyError:
        return (
            None,
            "none",
            [
                make_failure(
                    FailureCode.DUPLICATE_JSON_KEY,
                    "Response JSON contains a duplicate object key",
                )
            ],
        )
    except (json.JSONDecodeError, ValueError):
        return (
            None,
            "none",
            [
                make_failure(
                    FailureCode.MALFORMED_JSON,
                    "Response is not one valid JSON object",
                )
            ],
        )
    if not isinstance(parsed, dict):
        return (
            None,
            method,
            [
                make_failure(
                    FailureCode.TOP_LEVEL_NOT_OBJECT,
                    "Response JSON top-level value must be an object",
                )
            ],
        )
    return parsed, method, []


def _unavailable_criterion(
    criterion: str,
    failures: tuple[Failure, ...] = (),
) -> CriterionResult:
    return CriterionResult(
        criterion=criterion,
        score=None,
        confidence=None,
        justification=None,
        quotes=(),
        quote_checks=(),
        score_available=False,
        confidence_valid=False,
        justification_valid=False,
        quotes_valid=False,
        evidence_valid=False,
        format_valid=False,
        failures=failures,
    )


def _safe_finite_number(value: Any) -> tuple[float | None, str | None]:
    """Convert a JSON numeric value without ever raising OverflowError.

    Returns ``(number, None)`` for finite numbers and ``(None, reason)`` for
    booleans, non-numeric values, overflowing integers or non-finite floats.
    The reason is a fixed diagnostic token, never the generated value.
    """
    if isinstance(value, bool):
        return None, "boolean"
    if isinstance(value, int):
        try:
            number = float(value)
        except (OverflowError, ValueError):
            return None, "numeric_overflow"
    elif isinstance(value, float):
        number = value
    else:
        return None, "non_numeric"
    if not math.isfinite(number):
        return None, "non_finite"
    return number, None


def _validate_score(
    entry: MappingABC[str, Any], criterion: str
) -> tuple[float | None, bool, Failure | None]:
    if "score" not in entry:
        return (
            None,
            False,
            make_failure(
                FailureCode.MISSING_SCORE,
                "Criterion entry is missing score",
                criterion=criterion,
            ),
        )
    number, reason = _safe_finite_number(entry["score"])
    if reason is not None:
        return (
            None,
            False,
            make_failure(
                FailureCode.INVALID_SCORE,
                "Score must be a finite JSON number on the frozen half-point "
                "grid; string coercion, booleans, overflow, rounding and "
                "clamping are forbidden",
                criterion=criterion,
                details={"reason": reason},
            ),
        )
    assert number is not None
    if number not in SCORE_GRID:
        return (
            None,
            False,
            make_failure(
                FailureCode.INVALID_SCORE,
                "Score is not on the frozen nine-point grid; rounding and "
                "clamping are forbidden",
                criterion=criterion,
                details={"reason": "off_grid"},
            ),
        )
    return number, True, None


def _validate_confidence(
    entry: MappingABC[str, Any], criterion: str
) -> tuple[float | None, bool, Failure | None]:
    if "confidence" not in entry:
        return (
            None,
            False,
            make_failure(
                FailureCode.MISSING_CONFIDENCE,
                "Criterion entry is missing confidence",
                criterion=criterion,
            ),
        )
    number, reason = _safe_finite_number(entry["confidence"])
    if reason is not None or number < 0.0 or number > 1.0:
        return (
            None,
            False,
            make_failure(
                FailureCode.INVALID_CONFIDENCE,
                "Confidence must be a finite JSON number in [0, 1]; "
                "booleans, strings, overflow and out-of-range values are "
                "forbidden",
                criterion=criterion,
                details={
                    "reason": reason
                    if reason is not None
                    else "out_of_range"
                },
            ),
        )
    return number, True, None


def _validate_justification(
    entry: MappingABC[str, Any], criterion: str
) -> tuple[str | None, bool, Failure | None]:
    if "justification" not in entry:
        return (
            None,
            False,
            make_failure(
                FailureCode.MISSING_JUSTIFICATION,
                "Criterion entry is missing justification",
                criterion=criterion,
            ),
        )
    value = entry["justification"]
    if not isinstance(value, str) or value.strip() == "":
        return (
            None,
            False,
            make_failure(
                FailureCode.INVALID_JUSTIFICATION,
                "Justification must be a nonempty string",
                criterion=criterion,
            ),
        )
    return value, True, None


def _validate_quotes(
    entry: MappingABC[str, Any],
    criterion: str,
    essay_text: str,
    normalized_essay: str,
) -> tuple[
    tuple[str, ...],
    tuple[QuoteCheck, ...],
    bool,
    bool,
    tuple[Failure, ...],
]:
    if "quotes" not in entry:
        return (
            (),
            (),
            False,
            False,
            (
                make_failure(
                    FailureCode.MISSING_QUOTES,
                    "Criterion entry is missing quotes",
                    criterion=criterion,
                ),
            ),
        )
    raw_quotes = entry["quotes"]
    if not isinstance(raw_quotes, list) or not (1 <= len(raw_quotes) <= 2):
        return (
            (),
            (),
            False,
            False,
            (
                make_failure(
                    FailureCode.INVALID_QUOTES,
                    "Quotes must be an array of one or two nonempty strings",
                    criterion=criterion,
                ),
            ),
        )
    if any(
        not isinstance(quote, str) or quote.strip() == ""
        for quote in raw_quotes
    ):
        return (
            (),
            (),
            False,
            False,
            (
                make_failure(
                    FailureCode.INVALID_QUOTES,
                    "Quotes must be an array of one or two nonempty strings",
                    criterion=criterion,
                ),
            ),
        )
    quotes = tuple(raw_quotes)
    checks: list[QuoteCheck] = []
    failures: list[Failure] = []
    for index, quote in enumerate(quotes):
        exact = quote in essay_text
        normalized = normalize_text_basic(quote) in normalized_essay
        checks.append(
            QuoteCheck(
                text=quote,
                exact_match=exact,
                normalized_match=normalized,
            )
        )
        if not exact:
            failures.append(
                make_failure(
                    FailureCode.QUOTE_NOT_EXACT,
                    f"Quote at index {index} does not occur verbatim in the essay",
                    criterion=criterion,
                )
            )
    evidence_valid = not failures
    return quotes, tuple(checks), True, evidence_valid, tuple(failures)


def _evaluate_criterion(
    criterion: str,
    entry: Any,
    essay_text: str,
    normalized_essay: str,
) -> CriterionResult:
    if not isinstance(entry, MappingABC):
        return _unavailable_criterion(
            criterion,
            (
                make_failure(
                    FailureCode.INVALID_CRITERION_ENTRY,
                    "Criterion value must be a JSON object",
                    criterion=criterion,
                ),
            ),
        )

    failures: list[Failure] = []
    entry_keys_valid = set(entry) == _REQUIRED_CRITERION_KEYS
    extra_keys = sorted(set(entry) - _REQUIRED_CRITERION_KEYS)
    # Missing required fields receive their specific field failures below;
    # only unexpected extra fields are a separate schema violation. This keeps
    # missing quotes an evidence-only failure rather than a retryable schema
    # failure, per the frozen failure contract.
    if extra_keys:
        failures.append(
            make_failure(
                FailureCode.INVALID_CRITERION_KEYS,
                "Criterion entry has unexpected keys; expected exactly "
                "score, confidence, justification and quotes",
                criterion=criterion,
                details={"extra_keys": extra_keys},
            )
        )

    score, score_available, score_failure = _validate_score(entry, criterion)
    if score_failure is not None:
        failures.append(score_failure)

    confidence, confidence_valid, confidence_failure = _validate_confidence(
        entry, criterion
    )
    if confidence_failure is not None:
        failures.append(confidence_failure)

    justification, justification_valid, justification_failure = (
        _validate_justification(entry, criterion)
    )
    if justification_failure is not None:
        failures.append(justification_failure)

    quotes, quote_checks, quotes_valid, evidence_valid, quote_failures = (
        _validate_quotes(entry, criterion, essay_text, normalized_essay)
    )
    failures.extend(quote_failures)

    format_valid = (
        entry_keys_valid
        and confidence_valid
        and justification_valid
        and quotes_valid
    )
    return CriterionResult(
        criterion=criterion,
        score=score,
        confidence=confidence,
        justification=justification,
        quotes=quotes,
        quote_checks=quote_checks,
        score_available=score_available,
        confidence_valid=confidence_valid,
        justification_valid=justification_valid,
        quotes_valid=quotes_valid,
        evidence_valid=evidence_valid,
        format_valid=format_valid,
        failures=tuple(failures),
    )


def evaluate_response(
    response_text: str,
    essay_text: str,
    *,
    condition: str,
    configuration_sha256: str = "",
    rubric_payload_sha256: str = "",
    expected_payload_sha256: str | None = None,
    attempt: int = 1,
) -> ScoringResult:
    """Parse and validate one scorer response against the original essay.

    Never raises on malformed model output; every violation is represented by
    failures and availability/evidence flags. Programmer-input type errors raise
    ``TypeError``.
    """
    if not isinstance(response_text, str):
        raise TypeError("response_text must be a string")
    if not isinstance(essay_text, str):
        raise TypeError("essay_text must be a string")
    if not isinstance(condition, str) or condition not in {"full", "names", "shuffled"}:
        raise ValueError(
            "condition must be one of 'full', 'names', 'shuffled'"
        )
    if not isinstance(attempt, int) or isinstance(attempt, bool) or attempt < 1:
        raise ValueError("attempt must be a positive integer")
    expected_hash = (
        expected_payload_sha256
        if expected_payload_sha256 is not None
        else rubric_payload_sha256
    )

    parsed, method, parse_failures = _extract_json_object(response_text)
    if parsed is None:
        return ScoringResult(
            condition=condition,
            configuration_sha256=configuration_sha256,
            rubric_payload_sha256=rubric_payload_sha256,
            expected_payload_sha256=expected_hash,
            extraction_method=method,
            attempt=attempt,
            top_level_valid=False,
            criteria={
                criterion: _unavailable_criterion(criterion)
                for criterion in CRITERIA
            },
            failures=tuple(parse_failures),
        )

    top_failures: list[Failure] = []
    top_level_valid = True
    if set(parsed) != _REQUIRED_TOP_LEVEL_KEYS:
        missing = sorted(_REQUIRED_TOP_LEVEL_KEYS - set(parsed))
        extra = sorted(set(parsed) - _REQUIRED_TOP_LEVEL_KEYS)
        top_failures.append(
            make_failure(
                FailureCode.INVALID_TOP_LEVEL_KEYS,
                "Top-level object must contain exactly the criteria key; "
                "unexpected keys are forbidden",
                details={"missing_keys": missing, "extra_keys": extra},
            )
        )
        top_level_valid = False

    if "criteria" not in parsed:
        top_failures.append(
            make_failure(
                FailureCode.MISSING_CRITERIA,
                "Response is missing the criteria object",
            )
        )
        top_level_valid = False
        return ScoringResult(
            condition=condition,
            configuration_sha256=configuration_sha256,
            rubric_payload_sha256=rubric_payload_sha256,
            expected_payload_sha256=expected_hash,
            extraction_method=method,
            attempt=attempt,
            top_level_valid=False,
            criteria={
                criterion: _unavailable_criterion(criterion)
                for criterion in CRITERIA
            },
            failures=tuple(top_failures),
        )

    criteria_value = parsed["criteria"]
    if not isinstance(criteria_value, MappingABC):
        top_failures.append(
            make_failure(
                FailureCode.INVALID_CRITERIA_TYPE,
                "The criteria field must be a JSON object",
            )
        )
        return ScoringResult(
            condition=condition,
            configuration_sha256=configuration_sha256,
            rubric_payload_sha256=rubric_payload_sha256,
            expected_payload_sha256=expected_hash,
            extraction_method=method,
            attempt=attempt,
            top_level_valid=False,
            criteria={
                criterion: _unavailable_criterion(criterion)
                for criterion in CRITERIA
            },
            failures=tuple(top_failures),
        )

    normalized_essay = normalize_text_basic(essay_text)
    criteria_results: dict[str, CriterionResult] = {}
    for criterion in CRITERIA:
        if criterion not in criteria_value:
            top_level_valid = False
            criteria_results[criterion] = _unavailable_criterion(
                criterion,
                (
                    make_failure(
                        FailureCode.MISSING_CRITERION,
                        f"Criterion {criterion!r} is missing from criteria",
                        criterion=criterion,
                    ),
                ),
            )
            continue
        criteria_results[criterion] = _evaluate_criterion(
            criterion,
            criteria_value[criterion],
            essay_text,
            normalized_essay,
        )

    for key in sorted(set(criteria_value) - set(CRITERIA)):
        top_level_valid = False
        # The generated key is retained only in private details; the public
        # failure record carries no arbitrary model-generated key or value.
        top_failures.append(
            make_failure(
                FailureCode.UNEXPECTED_CRITERION,
                "Criteria object contains an unexpected criterion key",
                details={"unexpected_key": key},
            )
        )

    return ScoringResult(
        condition=condition,
        configuration_sha256=configuration_sha256,
        rubric_payload_sha256=rubric_payload_sha256,
        expected_payload_sha256=expected_hash,
        extraction_method=method,
        attempt=attempt,
        top_level_valid=top_level_valid,
        criteria=criteria_results,
        failures=tuple(top_failures),
    )
