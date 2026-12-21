"""Deterministic mock inference backends for tests and local orchestration.

No model, network, GPU or provider SDK is used. Scripted responses are consumed
in order; static responses are returned unchanged. Both record every request so
tests can verify identical prompts/settings across retries and regenerations.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from aes.backends.base import (
    BackendRequest,
    BackendResponse,
    InferenceBackend,
)

ScriptItem = BackendResponse | Callable[[BackendRequest], BackendResponse] | BaseException


class ScriptedMockBackend(InferenceBackend):
    """Consume a deterministic script of responses, callables or exceptions."""

    def __init__(
        self,
        script: Sequence[ScriptItem],
        *,
        backend_id: str = "mock.scripted.v1",
    ) -> None:
        if not isinstance(backend_id, str) or not backend_id.strip():
            raise ValueError("backend_id must be a nonempty string")
        self._script = tuple(script)
        self._backend_id = backend_id
        self._index = 0
        self.requests: list[BackendRequest] = []

    @property
    def backend_id(self) -> str:
        return self._backend_id

    @property
    def call_count(self) -> int:
        return len(self.requests)

    @property
    def remaining(self) -> int:
        return max(0, len(self._script) - self._index)

    def generate(self, request: BackendRequest) -> BackendResponse:
        self.requests.append(request)
        if self._index >= len(self._script):
            raise RuntimeError("ScriptedMockBackend script exhausted")
        item = self._script[self._index]
        self._index += 1
        if isinstance(item, BaseException):
            raise item
        if isinstance(item, BackendResponse):
            return item
        if callable(item):
            response = item(request)
            if not isinstance(response, BackendResponse):
                raise TypeError("script callable must return a BackendResponse")
            return response
        raise TypeError(
            "script items must be BackendResponse, callable or exception objects"
        )


class StaticMockBackend(InferenceBackend):
    """Return the same deterministic response on every call."""

    def __init__(
        self,
        response: BackendResponse | Callable[[BackendRequest], BackendResponse],
        *,
        backend_id: str = "mock.static.v1",
    ) -> None:
        if not isinstance(backend_id, str) or not backend_id.strip():
            raise ValueError("backend_id must be a nonempty string")
        self._response = response
        self._backend_id = backend_id
        self.requests: list[BackendRequest] = []

    @property
    def backend_id(self) -> str:
        return self._backend_id

    @property
    def call_count(self) -> int:
        return len(self.requests)

    def generate(self, request: BackendRequest) -> BackendResponse:
        self.requests.append(request)
        if callable(self._response):
            response = self._response(request)
        else:
            response = self._response
        if not isinstance(response, BackendResponse):
            raise TypeError("mock response must be a BackendResponse")
        return response


def record_requests(
    backend: ScriptedMockBackend | StaticMockBackend,
) -> list[BackendRequest]:
    """Return the recorded request list (convenience for tests)."""
    return list(backend.requests)


def scripted(*items: Any, backend_id: str = "mock.scripted.v1") -> ScriptedMockBackend:
    """Small convenience constructor for tests."""
    return ScriptedMockBackend(items, backend_id=backend_id)
