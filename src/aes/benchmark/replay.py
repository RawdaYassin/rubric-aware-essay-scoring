"""Replay backend preserving T03 request identity/validation/persistence.

The batch benchmark measures one real ``generate_batch`` call, stages each raw
backend response privately, then replays each response through the existing
``ScoringOrchestrator`` for the exact same ``BackendRequest``. Replay is keyed
by a canonical hash over the structured messages, immutable model identity and
effective generation configuration. If the orchestrator decides a bounded
transport retry or identical-prompt regeneration is required, an optional live
fallback backend performs that extra call and its latency is accounted for.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from aes.backends.base import (
    BackendRequest,
    BackendResponse,
    GenerationConfig,
    InferenceBackend,
    ModelIdentity,
    permanent_failure,
)
from aes.canonical_json import canonical_json_sha256

REPLAY_EXHAUSTED_CODE = "replay_exhausted"
REPLAY_MISMATCH_CODE = "replay_response_mismatch"


def backend_request_key(request: BackendRequest) -> str:
    """Canonical key for one exact structured model request."""
    if not isinstance(request, BackendRequest):
        raise TypeError("request must be a BackendRequest")
    return canonical_json_sha256(
        {
            "schema_version": "aes.benchmark_backend_request.v1",
            "messages_sha256": request.messages_sha256(),
            "model": request.model.to_dict(),
            "generation": request.generation.to_dict(),
        }
    )


@dataclass(frozen=True)
class ReplayExtraCall:
    """One bounded retry/regeneration backend call beyond the measured batch."""

    backend_request_key: str
    source: str
    status: str
    failure_code: str | None
    latency_seconds: float

    def to_private_dict(self) -> dict[str, Any]:
        return {
            "backend_request_key": self.backend_request_key,
            "source": self.source,
            "status": self.status,
            "failure_code": self.failure_code,
            "latency_seconds": self.latency_seconds,
        }


class ReplayBackend(InferenceBackend):
    """Replay measured batch responses for exact requests; optional live fallback."""

    def __init__(
        self,
        responses: Mapping[str, BackendResponse],
        *,
        fallback_backend: InferenceBackend | None = None,
        backend_id: str = "benchmark.replay.v1",
    ) -> None:
        if not isinstance(responses, Mapping) or not responses:
            raise ValueError("responses must be a nonempty request-key mapping")
        checked: dict[str, BackendResponse] = {}
        for key, response in responses.items():
            if not isinstance(key, str) or not key:
                raise ValueError("response keys must be nonempty strings")
            if not isinstance(response, BackendResponse):
                raise TypeError("responses must be BackendResponse objects")
            checked[key] = response
        if fallback_backend is not None and not isinstance(
            fallback_backend, InferenceBackend
        ):
            raise TypeError("fallback_backend must implement InferenceBackend")
        self._responses = checked
        self._fallback_backend = fallback_backend
        self._backend_id = backend_id
        self._consumed: set[str] = set()
        self._initial_calls = 0
        self._extra_calls: list[ReplayExtraCall] = []
        self._extra_seconds_by_key: dict[str, float] = {}
        self._seen_keys: set[str] = set()

    @property
    def backend_id(self) -> str:
        return self._backend_id

    @property
    def initial_calls(self) -> int:
        return self._initial_calls

    @property
    def extra_calls(self) -> tuple[ReplayExtraCall, ...]:
        return tuple(self._extra_calls)

    @property
    def extra_seconds_by_key(self) -> dict[str, float]:
        return dict(self._extra_seconds_by_key)

    @property
    def extra_call_count_by_key(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for call in self._extra_calls:
            counts[call.backend_request_key] = (
                counts.get(call.backend_request_key, 0) + 1
            )
        return counts

    @property
    def unconsumed_keys(self) -> set[str]:
        return set(self._responses) - self._consumed

    def generate(self, request: BackendRequest) -> BackendResponse:
        if not isinstance(request, BackendRequest):
            return permanent_failure(
                code=REPLAY_MISMATCH_CODE,
                message="Replay backend requires a BackendRequest",
            )
        key = backend_request_key(request)
        if key in self._responses and key not in self._consumed:
            self._consumed.add(key)
            self._seen_keys.add(key)
            self._initial_calls += 1
            return self._responses[key]
        if self._fallback_backend is None:
            self._seen_keys.add(key)
            self._extra_calls.append(
                ReplayExtraCall(
                    backend_request_key=key,
                    source="replay_exhausted",
                    status="permanent_failure",
                    failure_code=REPLAY_EXHAUSTED_CODE,
                    latency_seconds=0.0,
                )
            )
            return permanent_failure(
                code=REPLAY_EXHAUSTED_CODE,
                message=(
                    "No further recorded response is available and no live "
                    "fallback backend is configured"
                ),
            )
        started = time.perf_counter()
        try:
            response = self._fallback_backend.generate(request)
        except Exception:
            elapsed = time.perf_counter() - started
            self._extra_seconds_by_key[key] = (
                self._extra_seconds_by_key.get(key, 0.0) + elapsed
            )
            self._extra_calls.append(
                ReplayExtraCall(
                    backend_request_key=key,
                    source="live_fallback_exception",
                    status="exception",
                    failure_code="backend_exception",
                    latency_seconds=elapsed,
                )
            )
            raise
        elapsed = time.perf_counter() - started
        if not isinstance(response, BackendResponse):
            raise TypeError("fallback backend generate must return BackendResponse")
        self._seen_keys.add(key)
        self._extra_seconds_by_key[key] = (
            self._extra_seconds_by_key.get(key, 0.0) + elapsed
        )
        self._extra_calls.append(
            ReplayExtraCall(
                backend_request_key=key,
                source="live_fallback",
                status=response.status.value,
                failure_code=(
                    response.failure.code if response.failure is not None else None
                ),
                latency_seconds=elapsed,
            )
        )
        return response


def validate_batch_response_order(
    requests: Sequence[BackendRequest],
    responses: Sequence[BackendResponse],
    *,
    responses_alignment: Sequence[str] | None = None,
) -> list[tuple[BackendRequest, str, BackendResponse]]:
    """Bind every batch response to its exact request identity in order."""
    if len(requests) != len(responses):
        raise ValueError(
            "Batch backend returned a response count different from the request count"
        )
    bound: list[tuple[BackendRequest, str, BackendResponse]] = []
    keys: list[str] = []
    for index, (request, response) in enumerate(zip(requests, responses)):
        key = backend_request_key(request)
        if responses_alignment is not None and responses_alignment[index] != key:
            raise ValueError("Staged response alignment does not match request order")
        if not isinstance(response, BackendResponse):
            raise TypeError("Batch backend must return BackendResponse objects")
        keys.append(key)
        bound.append((request, key, response))
    if len(set(keys)) != len(keys):
        raise ValueError("Batch contains duplicate backend request identities")
    return bound
