"""Deterministic T03 scoring infrastructure.

This package contains no model/inference provider integration and performs no
network calls. It verifies configuration and condition-payload hashes before
scoring, parses/validates raw response text, separates numerical score
eligibility from auxiliary-field compliance, builds stable request identities,
orchestrates bounded transport retries and at-most-one identical-prompt
regeneration, and atomically persists attempts and checkpoints under a private
root. Mock backends are supplied separately in :mod:`aes.backends`.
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
from aes.scoring.identity import (
    REQUEST_IDENTITY_SCHEMA_VERSION,
    ScoringRequestIdentity,
    build_scoring_request_identity,
    identity_mapping,
    prompt_messages_sha256,
    request_identity_is_distinct,
)
from aes.scoring.orchestrator import (
    BackoffPolicy,
    ExecutionAttempt,
    ScoringExecution,
    ScoringInterruptedError,
    ScoringOrchestrator,
    ScoringRequest,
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
    aggregate_public_summary,
)
from aes.scoring.storage import (
    CHECKPOINT_SCHEMA_VERSION,
    STORE_SCHEMA_VERSION,
    AmbiguousRequestError,
    ConfigurationMismatchError,
    CorruptedArtifactError,
    CorruptedCheckpointError,
    MissingCheckpointError,
    ScoringResultStore,
    ScoringStorageError,
    StorageConflictError,
)

__all__ = [
    "AmbiguousRequestError",
    "AttemptSelection",
    "BackoffPolicy",
    "CHECKPOINT_SCHEMA_VERSION",
    "ConfigurationMismatchError",
    "CorruptedArtifactError",
    "CorruptedCheckpointError",
    "CriterionResult",
    "ExecutionAttempt",
    "Failure",
    "FailureCategory",
    "FailureCode",
    "MissingCheckpointError",
    "QuoteCheck",
    "REQUEST_IDENTITY_SCHEMA_VERSION",
    "SCORING_CONFIGURATION_SCHEMA_VERSION",
    "SCORING_RESULT_SCHEMA_VERSION",
    "STORE_SCHEMA_VERSION",
    "ScoringConfiguration",
    "ScoringExecution",
    "ScoringInterruptedError",
    "ScoringOrchestrator",
    "ScoringRequest",
    "ScoringRequestIdentity",
    "ScoringResult",
    "ScoringResultStore",
    "ScoringStorageError",
    "StorageConflictError",
    "aggregate_public_summary",
    "build_scoring_configuration",
    "build_scoring_request_identity",
    "compute_configuration_sha256",
    "evaluate_response",
    "identity_mapping",
    "prompt_messages_sha256",
    "request_identity_is_distinct",
    "score_response",
    "select_first_eligible_attempt",
    "should_retry_attempt",
    "validate_scoring_configuration",
]
