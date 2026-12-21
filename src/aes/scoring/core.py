"""Scorer core validation and deterministic selection policy.

No model inference is performed here. A backend adapter supplies raw response
text; this module verifies the scoring configuration and expected/actual
condition-payload hashes, parses/validates the response, separates numerical
score eligibility from auxiliary-field compliance, and applies the frozen
at-most-one regeneration policy without altering or correcting model scores.

Numerical-score eligibility requires one parsed, structurally valid response
with all six grid scores. Invalid confidence, justification or quotations are
recorded separately and never make the six scores ineligible. Only parse,
schema, score and truncation failures permit one identical-prompt regeneration.
Transport retries are handled by the execution orchestrator, not here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from aes.rubrics.conditions import CONDITIONS
from aes.rubrics.errors import RubricValidationError
from aes.scoring.config import (
    ScoringConfiguration,
    validate_scoring_configuration,
)
from aes.scoring.parser import evaluate_response
from aes.scoring.result import ScoringResult


def score_response(
    *,
    response_text: str,
    essay_text: str,
    condition: str,
    rubric_payload: Mapping[str, Any],
    configuration: ScoringConfiguration,
    attempt: int = 1,
) -> ScoringResult:
    """Verify configuration/payload binding, then parse and validate output.

    Expected versus actual condition-payload SHA-256 is checked before any
    response field is interpreted; a mismatched or substituted payload fails
    closed with ``RubricValidationError``.
    """
    validate_scoring_configuration(configuration)
    if condition not in CONDITIONS:
        raise RubricValidationError(
            f"Unknown experimental condition {condition!r}; expected one of {CONDITIONS}"
        )
    actual_payload_sha256 = configuration.verify_payload(
        condition, rubric_payload
    )
    expected_payload_sha256 = configuration.condition_payload_sha256[condition]
    if actual_payload_sha256 != expected_payload_sha256:
        raise RubricValidationError(
            f"{condition} condition payload SHA-256 mismatch before scoring: "
            f"expected {expected_payload_sha256}, got {actual_payload_sha256}"
        )
    return evaluate_response(
        response_text,
        essay_text,
        condition=condition,
        configuration_sha256=configuration.configuration_sha256,
        rubric_payload_sha256=actual_payload_sha256,
        expected_payload_sha256=expected_payload_sha256,
        attempt=attempt,
    )


def should_retry_attempt(
    result: ScoringResult,
    *,
    attempt: int,
    max_attempts: int = 2,
) -> bool:
    """Return whether the identical-prompt regeneration policy permits a retry.

    At most one identical-prompt regeneration is allowed (default maximum of
    two attempts). Only parse, schema, score and truncation failures qualify.
    Confidence, justification and quote failures are auxiliary-field failures
    and never trigger regeneration or score correction by themselves.
    """
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1")
    if attempt < 1:
        raise ValueError("attempt must be a positive integer")
    if attempt >= max_attempts:
        return False
    if result.eligible_for_selection:
        return False
    return result.retry_eligible


@dataclass(frozen=True)
class AttemptSelection:
    """Deterministic selection among one or two attempts, retaining diagnostics."""

    selected: ScoringResult | None
    attempts: tuple[ScoringResult, ...]
    first_attempt_valid: bool
    recovered: bool
    exhausted: bool

    @property
    def selected_attempt_number(self) -> int | None:
        return self.selected.attempt if self.selected is not None else None

    def to_dict(self, *, include_evidence_text: bool = True) -> dict[str, Any]:
        return {
            "selected_attempt_number": self.selected_attempt_number,
            "first_attempt_valid": self.first_attempt_valid,
            "recovered": self.recovered,
            "exhausted": self.exhausted,
            "selected": (
                self.selected.to_dict(
                    include_evidence_text=include_evidence_text
                )
                if self.selected is not None
                else None
            ),
            "attempts": [
                attempt.to_dict(include_evidence_text=include_evidence_text)
                for attempt in self.attempts
            ],
        }


def select_first_eligible_attempt(
    attempts: Sequence[ScoringResult],
    *,
    max_attempts: int = 2,
) -> AttemptSelection:
    """Select the first numerically eligible output; retain all diagnostics.

    Auxiliary-field failures (confidence, justification or quotations) do not
    trigger regeneration, so a result with all six valid scores and only those
    failures is eligible on its first attempt. If the first attempt has a
    retryable parse/schema/score/truncation failure, a second attempt is
    eligible only when it supplies six valid numerical scores. Scores from
    different attempts are never combined.
    """
    if not isinstance(attempts, Sequence) or isinstance(attempts, (str, bytes)):
        raise TypeError("attempts must be a sequence of ScoringResult objects")
    if not attempts:
        raise ValueError("At least one scoring attempt is required")
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1")
    if len(attempts) > max_attempts:
        raise ValueError(
            f"At most {max_attempts} attempts are allowed; got {len(attempts)}"
        )
    if any(not isinstance(result, ScoringResult) for result in attempts):
        raise TypeError("attempts must contain only ScoringResult objects")

    first = attempts[0]
    for index, result in enumerate(attempts, start=1):
        if result.condition != first.condition:
            raise ValueError("Attempts must belong to the same condition")
        if result.configuration_sha256 != first.configuration_sha256:
            raise ValueError("Attempts must share the same scoring configuration")
        if result.rubric_payload_sha256 != first.rubric_payload_sha256:
            raise ValueError("Attempts must share the same rubric payload hash")
        if result.expected_payload_sha256 != first.expected_payload_sha256:
            raise ValueError("Attempts must share the same expected payload hash")
        if result.attempt != index:
            raise ValueError("Attempt numbers must be contiguous from 1")

    first_attempt_valid = first.eligible_for_selection
    selected: ScoringResult | None = None
    if first_attempt_valid:
        selected = first
    else:
        for result in attempts[1:]:
            if result.eligible_for_selection:
                selected = result
                break
    recovered = (
        selected is not None
        and selected.attempt > 1
    )
    exhausted = selected is None and len(attempts) >= max_attempts
    return AttemptSelection(
        selected=selected,
        attempts=tuple(attempts),
        first_attempt_valid=first_attempt_valid,
        recovered=recovered,
        exhausted=exhausted,
    )
