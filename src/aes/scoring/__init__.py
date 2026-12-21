"""Deterministic T03 scorer core, result schema and configuration identity.

This package contains no model/inference adapter and performs no network or
model calls. It verifies configuration and condition-payload hashes before
scoring raw response text and separates score availability from format and
quote-evidence validity.
"""

from aes.scoring.config import (
    SCORING_CONFIGURATION_SCHEMA_VERSION,
    ScoringConfiguration,
    build_scoring_configuration,
    compute_configuration_sha256,
    validate_scoring_configuration,
)
from aes.scoring.core import (
    AttemptSelection,
    score_response,
    select_first_eligible_attempt,
    should_retry_attempt,
)
from aes.scoring.parser import evaluate_response
from aes.scoring.result import (
    SCORING_RESULT_SCHEMA_VERSION,
    CriterionResult,
    Failure,
    FailureCategory,
    FailureCode,
    QuoteCheck,
    ScoringResult,
)

__all__ = [
    "AttemptSelection",
    "CriterionResult",
    "Failure",
    "FailureCategory",
    "FailureCode",
    "QuoteCheck",
    "SCORING_CONFIGURATION_SCHEMA_VERSION",
    "SCORING_RESULT_SCHEMA_VERSION",
    "ScoringConfiguration",
    "ScoringResult",
    "build_scoring_configuration",
    "compute_configuration_sha256",
    "evaluate_response",
    "score_response",
    "select_first_eligible_attempt",
    "should_retry_attempt",
    "validate_scoring_configuration",
]
