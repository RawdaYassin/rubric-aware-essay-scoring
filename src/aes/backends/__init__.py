"""Model-independent inference backend contract and deterministic mocks.

No actual inference provider is integrated. Future adapters implement the
``InferenceBackend`` protocol without changing scoring orchestration.
"""

from aes.backends.base import (
    BackendFailure,
    BackendMessage,
    BackendRequest,
    BackendResponse,
    ExecutionStatus,
    FailureKind,
    GenerationConfig,
    InferenceBackend,
    ModelIdentity,
    failure_response,
    messages_from_dicts,
    permanent_failure,
    resource_failure,
    success_response,
    transient_failure,
    truncation_response,
)
from aes.backends.mock import (
    ScriptedMockBackend,
    StaticMockBackend,
    record_requests,
    scripted,
)

__all__ = [
    "BackendFailure",
    "BackendMessage",
    "BackendRequest",
    "BackendResponse",
    "ExecutionStatus",
    "FailureKind",
    "GenerationConfig",
    "InferenceBackend",
    "ModelIdentity",
    "ScriptedMockBackend",
    "StaticMockBackend",
    "failure_response",
    "messages_from_dicts",
    "permanent_failure",
    "record_requests",
    "resource_failure",
    "scripted",
    "success_response",
    "transient_failure",
    "truncation_response",
]
