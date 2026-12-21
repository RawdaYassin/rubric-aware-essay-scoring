"""Result schema and failure classification for deterministic T03 scoring.

The schema deliberately separates:

- **Score availability:** whether a criterion has a valid numeric score on the
  frozen nine-point grid. Missing/invalid scores are unavailable and are never
  imputed from other criteria.
- **Format compliance:** response/criterion structure, confidence and
  justification validity.
- **Evidence authenticity:** 1–2 nonempty quotes that occur verbatim in the
  original decoded essay. A valid score with unsupported quotes remains
  available for score analysis and is marked as an evidence failure.

Private results may contain justifications and quotes; public helpers omit
evidence text to avoid persisting restricted essay-derived content.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import Any, Mapping, Sequence

from aes.data.schema import CRITERIA

SCORING_RESULT_SCHEMA_VERSION = "aes.scoring_result.v1"


class FailureCategory(StrEnum):
    """Coarse failure classes used in reporting and retry decisions."""

    TRANSPORT = "transport"
    TRUNCATION = "truncation"
    PARSE = "parse"
    SCHEMA = "schema"
    SCORE = "score"
    CONFIDENCE_JUSTIFICATION = "confidence_justification"
    QUOTE = "quote"


class FailureCode(StrEnum):
    """Deterministic failure codes recorded for every invalid field."""

    EMPTY_RESPONSE = "empty_response"
    MALFORMED_JSON = "malformed_json"
    DUPLICATE_JSON_KEY = "duplicate_json_key"
    TOP_LEVEL_NOT_OBJECT = "top_level_not_object"
    INVALID_TOP_LEVEL_KEYS = "invalid_top_level_keys"
    MISSING_CRITERIA = "missing_criteria"
    INVALID_CRITERIA_TYPE = "invalid_criteria_type"
    MISSING_CRITERION = "missing_criterion"
    UNEXPECTED_CRITERION = "unexpected_criterion"
    INVALID_CRITERION_ENTRY = "invalid_criterion_entry"
    INVALID_CRITERION_KEYS = "invalid_criterion_keys"
    MISSING_SCORE = "missing_score"
    INVALID_SCORE = "invalid_score"
    MISSING_CONFIDENCE = "missing_confidence"
    INVALID_CONFIDENCE = "invalid_confidence"
    MISSING_JUSTIFICATION = "missing_justification"
    INVALID_JUSTIFICATION = "invalid_justification"
    MISSING_QUOTES = "missing_quotes"
    INVALID_QUOTES = "invalid_quotes"
    QUOTE_NOT_EXACT = "quote_not_exact"
    TRANSPORT_FAILURE = "transport_failure"
    TRUNCATED_RESPONSE = "truncated_response"


_FAILURE_CATEGORY_BY_CODE: dict[FailureCode, FailureCategory] = {
    FailureCode.EMPTY_RESPONSE: FailureCategory.PARSE,
    FailureCode.MALFORMED_JSON: FailureCategory.PARSE,
    FailureCode.DUPLICATE_JSON_KEY: FailureCategory.PARSE,
    FailureCode.TOP_LEVEL_NOT_OBJECT: FailureCategory.SCHEMA,
    FailureCode.INVALID_TOP_LEVEL_KEYS: FailureCategory.SCHEMA,
    FailureCode.MISSING_CRITERIA: FailureCategory.SCHEMA,
    FailureCode.INVALID_CRITERIA_TYPE: FailureCategory.SCHEMA,
    FailureCode.MISSING_CRITERION: FailureCategory.SCHEMA,
    FailureCode.UNEXPECTED_CRITERION: FailureCategory.SCHEMA,
    FailureCode.INVALID_CRITERION_ENTRY: FailureCategory.SCHEMA,
    FailureCode.INVALID_CRITERION_KEYS: FailureCategory.SCHEMA,
    FailureCode.MISSING_SCORE: FailureCategory.SCORE,
    FailureCode.INVALID_SCORE: FailureCategory.SCORE,
    FailureCode.MISSING_CONFIDENCE: FailureCategory.CONFIDENCE_JUSTIFICATION,
    FailureCode.INVALID_CONFIDENCE: FailureCategory.CONFIDENCE_JUSTIFICATION,
    FailureCode.MISSING_JUSTIFICATION: FailureCategory.CONFIDENCE_JUSTIFICATION,
    FailureCode.INVALID_JUSTIFICATION: FailureCategory.CONFIDENCE_JUSTIFICATION,
    FailureCode.MISSING_QUOTES: FailureCategory.QUOTE,
    FailureCode.INVALID_QUOTES: FailureCategory.QUOTE,
    FailureCode.QUOTE_NOT_EXACT: FailureCategory.QUOTE,
    FailureCode.TRANSPORT_FAILURE: FailureCategory.TRANSPORT,
    FailureCode.TRUNCATED_RESPONSE: FailureCategory.TRUNCATION,
}

# Only failures that make the six-score response structurally unusable or
# numerically invalid justify one identical-prompt regeneration. Auxiliary
# fields (confidence, justification, quotes) are recorded separately and never
# trigger regeneration by themselves. Transport failures are handled by the
# bounded transport-retry loop, not by response regeneration.
_REGENERATION_CATEGORIES: frozenset[FailureCategory] = frozenset(
    {
        FailureCategory.TRUNCATION,
        FailureCategory.PARSE,
        FailureCategory.SCHEMA,
        FailureCategory.SCORE,
    }
)


@dataclass(frozen=True)
class Failure:
    """One deterministic failure; public messages never embed generated text.

    ``details`` is restricted diagnostic material (for example the names of
    unexpected generated keys). It is emitted only by private serializers and
    must never be routed to public reports or logs.
    """

    code: FailureCode
    message: str
    criterion: str | None = None
    details: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.details is not None:
            object.__setattr__(
                self, "details", MappingProxyType(dict(self.details))
            )

    @property
    def category(self) -> FailureCategory:
        return _FAILURE_CATEGORY_BY_CODE[self.code]

    @property
    def retry_eligible(self) -> bool:
        """Whether this failure permits one identical-prompt regeneration."""
        return self.category in _REGENERATION_CATEGORIES

    @property
    def transport_retry_eligible(self) -> bool:
        """Whether this failure is handled by the transport-retry policy."""
        return self.category is FailureCategory.TRANSPORT

    def to_dict(self, *, include_details: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "code": self.code.value,
            "category": self.category.value,
            "criterion": self.criterion,
            "message": self.message,
            "retry_eligible": self.retry_eligible,
            "transport_retry_eligible": self.transport_retry_eligible,
        }
        if include_details and self.details is not None:
            payload["details"] = dict(self.details)
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "Failure":
        return cls(
            code=FailureCode(payload["code"]),
            message=str(payload["message"]),
            criterion=payload.get("criterion"),
            details=payload.get("details"),
        )


def make_failure(
    code: FailureCode,
    message: str,
    *,
    criterion: str | None = None,
    details: Mapping[str, Any] | None = None,
) -> Failure:
    return Failure(
        code=code,
        message=message,
        criterion=criterion,
        details=details,
    )


@dataclass(frozen=True)
class QuoteCheck:
    """Exact and diagnostic-normalized authenticity result for one quote."""

    text: str
    exact_match: bool
    normalized_match: bool

    def to_dict(self, *, include_text: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "exact_match": self.exact_match,
            "normalized_match": self.normalized_match,
        }
        if include_text:
            payload["text"] = self.text
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "QuoteCheck":
        return cls(
            text=str(payload.get("text", "")),
            exact_match=bool(payload["exact_match"]),
            normalized_match=bool(payload["normalized_match"]),
        )


@dataclass(frozen=True)
class CriterionResult:
    """Validated score/evidence result for one analytic criterion."""

    criterion: str
    score: float | None
    confidence: float | None
    justification: str | None
    quotes: tuple[str, ...]
    quote_checks: tuple[QuoteCheck, ...]
    score_available: bool
    confidence_valid: bool
    justification_valid: bool
    quotes_valid: bool
    evidence_valid: bool
    format_valid: bool
    failures: tuple[Failure, ...]

    @property
    def fully_valid(self) -> bool:
        return self.score_available and self.format_valid and self.evidence_valid

    def to_dict(
        self,
        *,
        include_evidence_text: bool = True,
        include_failure_details: bool = True,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "criterion": self.criterion,
            "score": self.score,
            "score_available": self.score_available,
            "confidence": self.confidence,
            "confidence_valid": self.confidence_valid,
            "justification_valid": self.justification_valid,
            "quotes_valid": self.quotes_valid,
            "evidence_valid": self.evidence_valid,
            "format_valid": self.format_valid,
            "fully_valid": self.fully_valid,
            "quote_checks": [
                check.to_dict(include_text=include_evidence_text)
                for check in self.quote_checks
            ],
            "failures": [
                failure.to_dict(include_details=include_failure_details)
                for failure in self.failures
            ],
        }
        if include_evidence_text:
            payload["justification"] = self.justification
            payload["quotes"] = list(self.quotes)
        else:
            payload["justification_present"] = self.justification is not None
            payload["quote_count"] = len(self.quotes)
            payload["exact_quote_count"] = sum(
                1 for check in self.quote_checks if check.exact_match
            )
            payload["normalized_quote_count"] = sum(
                1 for check in self.quote_checks if check.normalized_match
            )
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "CriterionResult":
        return cls(
            criterion=str(payload["criterion"]),
            score=payload.get("score"),
            confidence=payload.get("confidence"),
            justification=payload.get("justification"),
            quotes=tuple(payload.get("quotes", ())),
            quote_checks=tuple(
                QuoteCheck.from_dict(check)
                for check in payload.get("quote_checks", ())
            ),
            score_available=bool(payload["score_available"]),
            confidence_valid=bool(payload["confidence_valid"]),
            justification_valid=bool(payload["justification_valid"]),
            quotes_valid=bool(payload["quotes_valid"]),
            evidence_valid=bool(payload["evidence_valid"]),
            format_valid=bool(payload["format_valid"]),
            failures=tuple(
                Failure.from_dict(failure)
                for failure in payload.get("failures", ())
            ),
        )


@dataclass(frozen=True)
class ScoringResult:
    """One scored attempt with separate score, format and evidence validity."""

    condition: str
    configuration_sha256: str
    rubric_payload_sha256: str
    expected_payload_sha256: str
    extraction_method: str
    attempt: int
    top_level_valid: bool
    criteria: Mapping[str, CriterionResult]
    failures: tuple[Failure, ...]
    schema_version: str = SCORING_RESULT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "criteria", MappingProxyType(dict(self.criteria))
        )

    @property
    def parsed(self) -> bool:
        return self.extraction_method != "none"

    @property
    def all_failures(self) -> tuple[Failure, ...]:
        criterion_failures = tuple(
            failure
            for criterion in CRITERIA
            for failure in self.criteria[criterion].failures
        )
        return self.failures + criterion_failures

    @property
    def failure_codes(self) -> tuple[str, ...]:
        return tuple(failure.code.value for failure in self.all_failures)

    @property
    def retry_eligible(self) -> bool:
        """Whether any failure permits one identical-prompt regeneration.

        Auxiliary confidence/justification/quote failures never qualify.
        """
        return any(failure.retry_eligible for failure in self.all_failures)

    @property
    def transport_retry_eligible(self) -> bool:
        return any(
            failure.transport_retry_eligible for failure in self.all_failures
        )

    @property
    def all_scores_available(self) -> bool:
        return all(
            self.criteria[criterion].score_available for criterion in CRITERIA
        )

    @property
    def all_auxiliary_fields_valid(self) -> bool:
        """Whether confidence, justification, quote structure and evidence pass."""
        return all(
            self.criteria[criterion].confidence_valid
            and self.criteria[criterion].justification_valid
            and self.criteria[criterion].quotes_valid
            and self.criteria[criterion].evidence_valid
            for criterion in CRITERIA
        )

    @property
    def all_format_valid(self) -> bool:
        return self.top_level_valid and all(
            self.criteria[criterion].format_valid for criterion in CRITERIA
        )

    @property
    def all_evidence_valid(self) -> bool:
        return all(
            self.criteria[criterion].evidence_valid for criterion in CRITERIA
        )

    @property
    def all_criteria_fully_valid(self) -> bool:
        return all(
            self.criteria[criterion].fully_valid for criterion in CRITERIA
        )

    @property
    def eligible_for_selection(self) -> bool:
        """Whether this attempt contributes six usable numerical scores.

        Eligibility requires one parsed, structurally valid response with all
        six valid grid scores and no parse/schema/score/truncation failure.
        Invalid confidence, justification or quotations are recorded separately
        and do not make an otherwise valid six-score response ineligible.
        """
        return (
            self.parsed
            and self.top_level_valid
            and self.all_scores_available
            and not self.retry_eligible
        )

    @property
    def score_eligible(self) -> bool:
        """Alias emphasizing numerical-score eligibility."""
        return self.eligible_for_selection

    @property
    def score_failure_count(self) -> int:
        return sum(
            1
            for failure in self.all_failures
            if failure.category
            in {FailureCategory.SCORE, FailureCategory.PARSE, FailureCategory.SCHEMA}
        )

    @property
    def confidence_justification_failure_count(self) -> int:
        return sum(
            1
            for failure in self.all_failures
            if failure.category is FailureCategory.CONFIDENCE_JUSTIFICATION
        )

    @property
    def evidence_failure_count(self) -> int:
        return sum(
            1
            for failure in self.all_failures
            if failure.category == FailureCategory.QUOTE
        )

    def scores(self) -> dict[str, float | None]:
        return {
            criterion: self.criteria[criterion].score for criterion in CRITERIA
        }

    def with_additional_failures(
        self, failures: tuple[Failure, ...]
    ) -> "ScoringResult":
        """Return a copy with extra execution-level failures (e.g. truncation)."""
        return ScoringResult(
            condition=self.condition,
            configuration_sha256=self.configuration_sha256,
            rubric_payload_sha256=self.rubric_payload_sha256,
            expected_payload_sha256=self.expected_payload_sha256,
            extraction_method=self.extraction_method,
            attempt=self.attempt,
            top_level_valid=self.top_level_valid,
            criteria=self.criteria,
            failures=self.failures + failures,
            schema_version=self.schema_version,
        )

    def to_dict(
        self,
        *,
        include_evidence_text: bool = True,
        include_failure_details: bool = True,
    ) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "condition": self.condition,
            "configuration_sha256": self.configuration_sha256,
            "rubric_payload_sha256": self.rubric_payload_sha256,
            "expected_payload_sha256": self.expected_payload_sha256,
            "extraction_method": self.extraction_method,
            "attempt": self.attempt,
            "parsed": self.parsed,
            "top_level_valid": self.top_level_valid,
            "all_scores_available": self.all_scores_available,
            "all_auxiliary_fields_valid": self.all_auxiliary_fields_valid,
            "all_format_valid": self.all_format_valid,
            "all_evidence_valid": self.all_evidence_valid,
            "all_criteria_fully_valid": self.all_criteria_fully_valid,
            "eligible_for_selection": self.eligible_for_selection,
            "score_eligible": self.score_eligible,
            "retry_eligible": self.retry_eligible,
            "failure_count": len(self.all_failures),
            "score_failure_count": self.score_failure_count,
            "confidence_justification_failure_count": (
                self.confidence_justification_failure_count
            ),
            "evidence_failure_count": self.evidence_failure_count,
            "failures": [
                failure.to_dict(include_details=include_failure_details)
                for failure in self.failures
            ],
            "criteria": {
                criterion: self.criteria[criterion].to_dict(
                    include_evidence_text=include_evidence_text,
                    include_failure_details=include_failure_details,
                )
                for criterion in CRITERIA
            },
        }

    def to_private_dict(self) -> dict[str, Any]:
        """Return restricted full detail including evidence and diagnostics."""
        return self.to_dict(
            include_evidence_text=True,
            include_failure_details=True,
        )

    def to_public_dict(self) -> dict[str, Any]:
        """Return a privacy-safe view without evidence text or diagnostics.

        Failure messages are fixed strings; generated keys and values are
        retained only in private ``details`` fields.
        """
        return self.to_dict(
            include_evidence_text=False,
            include_failure_details=False,
        )

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ScoringResult":
        return cls(
            condition=str(payload["condition"]),
            configuration_sha256=str(payload["configuration_sha256"]),
            rubric_payload_sha256=str(payload["rubric_payload_sha256"]),
            expected_payload_sha256=str(payload["expected_payload_sha256"]),
            extraction_method=str(payload["extraction_method"]),
            attempt=int(payload["attempt"]),
            top_level_valid=bool(payload["top_level_valid"]),
            criteria={
                criterion: CriterionResult.from_dict(
                    payload["criteria"][criterion]
                )
                for criterion in CRITERIA
            },
            failures=tuple(
                Failure.from_dict(failure)
                for failure in payload.get("failures", ())
            ),
            schema_version=str(
                payload.get("schema_version", SCORING_RESULT_SCHEMA_VERSION)
            ),
        )


def aggregate_public_summary(
    results: Sequence[ScoringResult],
) -> dict[str, Any]:
    """Return aggregate counts only; never row-level scores or evidence."""
    failure_code_counts: dict[str, int] = {}
    failure_category_counts: dict[str, int] = {}
    for result in results:
        for failure in result.all_failures:
            failure_code_counts[failure.code.value] = (
                failure_code_counts.get(failure.code.value, 0) + 1
            )
            failure_category_counts[failure.category.value] = (
                failure_category_counts.get(failure.category.value, 0) + 1
            )
    return {
        "result_count": len(results),
        "parsed_count": sum(1 for result in results if result.parsed),
        "score_eligible_count": sum(
            1 for result in results if result.eligible_for_selection
        ),
        "all_scores_available_count": sum(
            1 for result in results if result.all_scores_available
        ),
        "all_evidence_valid_count": sum(
            1 for result in results if result.all_evidence_valid
        ),
        "failure_code_counts": dict(sorted(failure_code_counts.items())),
        "failure_category_counts": dict(
            sorted(failure_category_counts.items())
        ),
    }
