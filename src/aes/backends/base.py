"""Model-independent inference backend contract.

This module defines the small boundary between scoring orchestration and any
future inference service. It contains no network client, model loader or
provider-specific code. A backend receives structured system/user messages,
an immutable model identity and an effective generation configuration, and
returns raw text plus execution metadata or a structured failure.

Failure classes are deliberately explicit:

- ``transient_failure``: timeout, throttling or another retryable transport
  condition; the orchestrator may perform at most two bounded retries.
- ``permanent_failure``: invalid request, authentication or other terminal
  condition; never retried.
- ``truncation``: generation stopped because the token cap was reached; the
  response is treated as unusable and may receive one identical-prompt
  regeneration.
- ``resource_failure``: out-of-memory or exhausted local/provider resource;
  reported explicitly and never automatically retried or substituted.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType
from typing import Any, Mapping, Protocol, Sequence, runtime_checkable

from aes.canonical_json import canonical_json_sha256


class ExecutionStatus(StrEnum):
    """Top-level outcome of one backend execution."""

    SUCCESS = "success"
    TRANSIENT_FAILURE = "transient_failure"
    PERMANENT_FAILURE = "permanent_failure"
    TRUNCATION = "truncation"
    RESOURCE_FAILURE = "resource_failure"


class FailureKind(StrEnum):
    """Structured failure classification carried by a backend response."""

    TRANSIENT = "transient"
    PERMANENT = "permanent"
    TRUNCATION = "truncation"
    RESOURCE = "resource"


_STATUS_BY_KIND: dict[FailureKind, ExecutionStatus] = {
    FailureKind.TRANSIENT: ExecutionStatus.TRANSIENT_FAILURE,
    FailureKind.PERMANENT: ExecutionStatus.PERMANENT_FAILURE,
    FailureKind.TRUNCATION: ExecutionStatus.TRUNCATION,
    FailureKind.RESOURCE: ExecutionStatus.RESOURCE_FAILURE,
}


@dataclass(frozen=True)
class BackendFailure:
    """Fixed, sanitized failure classification for one execution."""

    kind: FailureKind
    code: str
    message: str

    def __post_init__(self) -> None:
        if not isinstance(self.kind, FailureKind):
            raise TypeError("failure kind must be a FailureKind")
        if not isinstance(self.code, str) or not self.code.strip():
            raise ValueError("failure code must be a nonempty string")
        if not isinstance(self.message, str) or not self.message.strip():
            raise ValueError("failure message must be a nonempty string")

    @property
    def status(self) -> ExecutionStatus:
        return _STATUS_BY_KIND[self.kind]

    @property
    def transport_retryable(self) -> bool:
        return self.kind is FailureKind.TRANSIENT

    @property
    def regeneration_eligible(self) -> bool:
        return self.kind is FailureKind.TRUNCATION

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind.value,
            "status": self.status.value,
            "code": self.code,
            "message": self.message,
            "transport_retryable": self.transport_retryable,
            "regeneration_eligible": self.regeneration_eligible,
        }


@dataclass(frozen=True)
class BackendMessage:
    """One structured chat message (role + exact content)."""

    role: str
    content: str

    def __post_init__(self) -> None:
        if self.role not in {"system", "user"}:
            raise ValueError("backend message role must be 'system' or 'user'")
        if not isinstance(self.content, str) or self.content.strip() == "":
            raise ValueError("backend message content must be a nonempty string")

    def to_dict(self) -> dict[str, str]:
        return {"role": self.role, "content": self.content}


@dataclass(frozen=True)
class ModelIdentity:
    """Immutable model identifier and revision."""

    model_id: str
    revision: str

    def __post_init__(self) -> None:
        for label, value in (
            ("model_id", self.model_id),
            ("revision", self.revision),
        ):
            if not isinstance(value, str) or value.strip() == "":
                raise ValueError(f"{label} must be a nonempty string")
        if self.revision.strip().casefold() in {"latest", "main", "master", "head"}:
            raise ValueError(
                "model revision must be an immutable revision identifier, "
                "not a mutable branch or 'latest' label"
            )

    def to_dict(self) -> dict[str, str]:
        return {"model_id": self.model_id, "revision": self.revision}


@dataclass(frozen=True)
class GenerationConfig:
    """Effective generation settings used for every call in a request.

    Greedy decoding is the default. Sampling-only settings are rejected under
    greedy decoding so a configuration cannot imply an ineffective temperature
    or top-p value. ``extra`` is reserved for backend-specific settings that
    must also participate in the effective-configuration hash.
    """

    do_sample: bool = False
    seed: int = 42
    max_new_tokens: int = 1024
    repetition_penalty: float = 1.0
    temperature: float | None = None
    top_p: float | None = None
    extra: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.do_sample, bool):
            raise TypeError("do_sample must be a boolean")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TypeError("seed must be an integer")
        if isinstance(self.max_new_tokens, bool) or not isinstance(
            self.max_new_tokens, int
        ):
            raise TypeError("max_new_tokens must be an integer")
        if self.max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")
        if not math.isfinite(self.repetition_penalty) or self.repetition_penalty <= 0:
            raise ValueError("repetition_penalty must be finite and positive")
        if self.temperature is not None:
            if not math.isfinite(self.temperature) or self.temperature < 0:
                raise ValueError("temperature must be finite and non-negative")
            if not self.do_sample:
                raise ValueError(
                    "temperature must be omitted under greedy decoding"
                )
        if self.top_p is not None:
            if not math.isfinite(self.top_p) or not (0.0 < self.top_p <= 1.0):
                raise ValueError("top_p must be finite in (0, 1]")
            if not self.do_sample:
                raise ValueError("top_p must be omitted under greedy decoding")
        if not isinstance(self.extra, Mapping):
            raise TypeError("extra must be a mapping")
        object.__setattr__(self, "extra", MappingProxyType(dict(self.extra)))
        # Fail early if extra contains values that cannot be canonicalized.
        canonical_json_sha256(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "do_sample": self.do_sample,
            "seed": self.seed,
            "max_new_tokens": self.max_new_tokens,
            "repetition_penalty": self.repetition_penalty,
            "temperature": self.temperature,
            "top_p": self.top_p,
        }
        if self.extra:
            payload["extra"] = dict(self.extra)
        return payload

    def configuration_sha256(self) -> str:
        """Canonical hash of the effective generation configuration."""
        return canonical_json_sha256(self.to_dict())


@dataclass(frozen=True)
class BackendRequest:
    """Structured backend input; contains no labels, demographics or IDs."""

    messages: tuple[BackendMessage, ...]
    model: ModelIdentity
    generation: GenerationConfig

    def __post_init__(self) -> None:
        if not isinstance(self.messages, tuple) or not self.messages:
            raise TypeError("messages must be a nonempty tuple")
        if any(not isinstance(message, BackendMessage) for message in self.messages):
            raise TypeError("messages must contain only BackendMessage objects")
        roles = [message.role for message in self.messages]
        if roles != ["system", "user"]:
            raise ValueError(
                "messages must contain exactly one system message followed by "
                "one user message"
            )
        if not isinstance(self.model, ModelIdentity):
            raise TypeError("model must be a ModelIdentity")
        if not isinstance(self.generation, GenerationConfig):
            raise TypeError("generation must be a GenerationConfig")

    def messages_sha256(self) -> str:
        """Exact rendered-prompt hash over structured role/content messages."""
        return canonical_json_sha256(
            {"messages": [message.to_dict() for message in self.messages]}
        )

    def to_dict(self, *, include_messages: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model.to_dict(),
            "generation": self.generation.to_dict(),
            "messages_sha256": self.messages_sha256(),
        }
        if include_messages:
            payload["messages"] = [message.to_dict() for message in self.messages]
        return payload


@dataclass(frozen=True)
class BackendResponse:
    """One backend execution result with optional usage and timing metadata."""

    status: ExecutionStatus
    raw_text: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    latency_seconds: float | None = None
    finish_reason: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    failure: BackendFailure | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.status, ExecutionStatus):
            raise TypeError("status must be an ExecutionStatus")
        if self.status is ExecutionStatus.SUCCESS:
            if not isinstance(self.raw_text, str):
                raise ValueError("successful response requires raw_text")
            if self.failure is not None:
                raise ValueError("successful response cannot carry a failure")
        else:
            if self.failure is None:
                raise ValueError("failed response requires a structured failure")
            if self.failure.status is not self.status:
                raise ValueError("failure kind and execution status disagree")
            if self.status is not ExecutionStatus.TRUNCATION and self.raw_text is not None:
                raise ValueError(
                    "non-truncation failures must not carry raw response text"
                )
        if self.raw_text is not None and not isinstance(self.raw_text, str):
            raise TypeError("raw_text must be a string or None")
        for label, value in (
            ("input_tokens", self.input_tokens),
            ("output_tokens", self.output_tokens),
        ):
            if value is not None and (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value < 0
            ):
                raise ValueError(f"{label} must be a nonnegative integer or None")
        if self.latency_seconds is not None and (
            isinstance(self.latency_seconds, bool)
            or not isinstance(self.latency_seconds, (int, float))
            or not math.isfinite(self.latency_seconds)
            or self.latency_seconds < 0
        ):
            raise ValueError("latency_seconds must be finite and nonnegative")
        if self.finish_reason is not None and not isinstance(
            self.finish_reason, str
        ):
            raise TypeError("finish_reason must be a string or None")
        if not isinstance(self.metadata, Mapping):
            raise TypeError("metadata must be a mapping")
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))

    @property
    def succeeded(self) -> bool:
        return self.status is ExecutionStatus.SUCCESS

    @property
    def usable_text(self) -> str | None:
        if self.status in {
            ExecutionStatus.SUCCESS,
            ExecutionStatus.TRUNCATION,
        }:
            return self.raw_text
        return None

    def to_private_dict(self) -> dict[str, Any]:
        """Full restricted record, including raw response text and metadata."""
        return {
            "status": self.status.value,
            "raw_text": self.raw_text,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "latency_seconds": self.latency_seconds,
            "finish_reason": self.finish_reason,
            "metadata": dict(self.metadata),
            "failure": self.failure.to_dict() if self.failure else None,
        }

    def to_public_dict(self) -> dict[str, Any]:
        """Aggregate-safe record without raw text or backend metadata."""
        return {
            "status": self.status.value,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "latency_seconds": self.latency_seconds,
            "finish_reason": self.finish_reason,
            "failure": (
                {
                    "kind": self.failure.kind.value,
                    "code": self.failure.code,
                    "message": self.failure.message,
                }
                if self.failure
                else None
            ),
        }

    @classmethod
    def from_private_dict(cls, payload: Mapping[str, Any]) -> "BackendResponse":
        failure_payload = payload.get("failure")
        failure = None
        if failure_payload is not None:
            failure = BackendFailure(
                kind=FailureKind(failure_payload["kind"]),
                code=str(failure_payload["code"]),
                message=str(failure_payload["message"]),
            )
        return cls(
            status=ExecutionStatus(payload["status"]),
            raw_text=payload.get("raw_text"),
            input_tokens=payload.get("input_tokens"),
            output_tokens=payload.get("output_tokens"),
            latency_seconds=payload.get("latency_seconds"),
            finish_reason=payload.get("finish_reason"),
            metadata=payload.get("metadata") or {},
            failure=failure,
        )


@runtime_checkable
class InferenceBackend(Protocol):
    """Minimal protocol implemented by deterministic mocks and future adapters."""

    @property
    def backend_id(self) -> str:
        """Stable backend identifier recorded in private execution metadata."""
        ...

    def generate(self, request: BackendRequest) -> BackendResponse:
        """Execute one request and return text or a structured failure."""
        ...


def success_response(
    raw_text: str,
    *,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
    latency_seconds: float | None = None,
    finish_reason: str = "stop",
    metadata: Mapping[str, Any] | None = None,
) -> BackendResponse:
    """Construct a successful deterministic backend response."""
    return BackendResponse(
        status=ExecutionStatus.SUCCESS,
        raw_text=raw_text,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        latency_seconds=latency_seconds,
        finish_reason=finish_reason,
        metadata=metadata or {},
    )


def failure_response(
    kind: FailureKind,
    code: str,
    message: str,
    *,
    raw_text: str | None = None,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
    latency_seconds: float | None = None,
    finish_reason: str | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> BackendResponse:
    """Construct a structured failure response without raising."""
    return BackendResponse(
        status=_STATUS_BY_KIND[kind],
        raw_text=raw_text,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        latency_seconds=latency_seconds,
        finish_reason=finish_reason,
        metadata=metadata or {},
        failure=BackendFailure(kind=kind, code=code, message=message),
    )


def transient_failure(
    code: str = "transport_error",
    message: str = "Transient backend transport failure",
    **kwargs: Any,
) -> BackendResponse:
    return failure_response(FailureKind.TRANSIENT, code, message, **kwargs)


def permanent_failure(
    code: str = "permanent_error",
    message: str = "Permanent backend failure",
    **kwargs: Any,
) -> BackendResponse:
    return failure_response(FailureKind.PERMANENT, code, message, **kwargs)


def truncation_response(
    raw_text: str | None,
    *,
    code: str = "output_truncated",
    message: str = "Generation reached the token limit before completion",
    **kwargs: Any,
) -> BackendResponse:
    return failure_response(
        FailureKind.TRUNCATION,
        code,
        message,
        raw_text=raw_text,
        finish_reason=kwargs.pop("finish_reason", "length"),
        **kwargs,
    )


def resource_failure(
    code: str = "resource_exhausted",
    message: str = "Backend resource exhausted (for example out of memory)",
    **kwargs: Any,
) -> BackendResponse:
    return failure_response(FailureKind.RESOURCE, code, message, **kwargs)


def messages_from_dicts(
    messages: Sequence[Mapping[str, str]],
) -> tuple[BackendMessage, ...]:
    """Convert rendered prompt dicts into the backend message contract."""
    return tuple(
        BackendMessage(role=str(message["role"]), content=str(message["content"]))
        for message in messages
    )
