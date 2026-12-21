"""End-to-end scoring orchestration with bounded retry and checkpointing.

Workflow for every experimental condition:

```text
essay input
  -> verified rubric condition payload + scoring configuration
  -> deterministic prompt builder (no essay ID, labels or demographics)
  -> deterministic request identity
  -> backend execution (transient transport retries, max two, bounded backoff)
  -> response parser + score/confidence/justification/quote validation
  -> at most one identical-prompt regeneration for parse/schema/score/
     truncation failures (never for auxiliary-field failures alone)
  -> first numerically eligible attempt selection
  -> atomic private persistence of every attempt and selected result
```

Transport retries and response regeneration are deliberately separate counters.
A transport retry repeats the same identical backend request after a transient
execution failure and does not parse or score a response. A regeneration is a
second generation call after a completed response failed structural/numerical
validation; it receives the exact same prompt and effective settings and may
occur at most once. Scores from different attempts are never combined.

Crash-safe persistence order for every backend call:

1. write an ``inflight`` marker;
2. persist updated call/retry/regeneration counters in the checkpoint;
3. invoke the backend;
4. persist the returned attempt record and update the checkpoint;
5. clear the inflight marker;
6. select/finalize or decide the next bounded action.

A crash between steps 2 and 5 leaves a marker. If no matching attempt record was
persisted, recovery treats completion as unknown and refuses to guess; an
explicit ``allow_ambiguous_restart=True`` archives the marker and proceeds only
within the remaining retry/regeneration budget. This deliberately does not
provide exactly-once inference semantics.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Callable, Mapping, Sequence

from aes.backends.base import (
    BackendFailure,
    BackendRequest,
    BackendResponse,
    ExecutionStatus,
    FailureKind,
    GenerationConfig,
    InferenceBackend,
    ModelIdentity,
    messages_from_dicts,
)
from aes.prompts.builder import BuiltPrompt, build_prompt
from aes.rubrics.conditions import CONDITIONS
from aes.rubrics.errors import RubricValidationError
from aes.scoring.config import ScoringConfiguration, validate_scoring_configuration
from aes.scoring.core import (
    AttemptSelection,
    score_response,
    select_first_eligible_attempt,
)
from aes.scoring.identity import (
    ScoringRequestIdentity,
    build_scoring_request_identity,
)
from aes.scoring.result import (
    FailureCategory,
    FailureCode,
    ScoringResult,
    aggregate_public_summary,
    make_failure,
)
from aes.scoring.storage import (
    CHECKPOINT_SCHEMA_VERSION,
    AmbiguousRequestError,
    ConfigurationMismatchError,
    CorruptedCheckpointError,
    ScoringResultStore,
    ScoringStorageError,
)


class ScoringInterruptedError(ScoringStorageError):
    """Wrapped unexpected backend exception; inflight completion is unknown."""


@dataclass(frozen=True)
class BackoffPolicy:
    """Bounded deterministic exponential backoff for transport retries."""

    base_seconds: float = 0.5
    factor: float = 2.0
    max_seconds: float = 4.0

    def __post_init__(self) -> None:
        for label, value in (
            ("base_seconds", self.base_seconds),
            ("factor", self.factor),
            ("max_seconds", self.max_seconds),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ValueError(f"{label} must be a finite number")
        if self.base_seconds < 0:
            raise ValueError("base_seconds must be nonnegative")
        if self.factor < 1:
            raise ValueError("factor must be at least 1")
        if self.max_seconds < 0:
            raise ValueError("max_seconds must be nonnegative")

    def delay(self, retry_number: int) -> float:
        """Return delay for retry 1 or 2, capped at max_seconds."""
        if retry_number < 1:
            raise ValueError("retry_number must be positive")
        try:
            raw = self.base_seconds * (self.factor ** (retry_number - 1))
        except OverflowError:
            raw = self.max_seconds
        return min(self.max_seconds, raw)


@dataclass(frozen=True)
class ScoringRequest:
    """Scorer-safe input bundle; deliberately contains no labels or metadata.

    ``essay_id`` is private bookkeeping used only for request identity and
    storage. The prompt builder receives only essay text, writing prompt,
    condition and verified rubric payload.
    """

    dataset_version: str
    essay_id: str
    essay_text: str
    writing_prompt: str
    condition: str
    repeat: int
    rubric_payload: Mapping[str, Any]
    configuration: ScoringConfiguration
    model: ModelIdentity
    generation: GenerationConfig

    def __post_init__(self) -> None:
        for label, value in (
            ("dataset_version", self.dataset_version),
            ("essay_id", self.essay_id),
        ):
            if not isinstance(value, str) or value.strip() == "":
                raise ValueError(f"{label} must be a nonempty string")
        if not isinstance(self.essay_text, str):
            raise TypeError("essay_text must be a string")
        if not isinstance(self.writing_prompt, str):
            raise TypeError("writing_prompt must be a string")
        if self.condition not in CONDITIONS:
            raise ValueError(
                f"condition must be one of {list(CONDITIONS)}, got {self.condition!r}"
            )
        if isinstance(self.repeat, bool) or not isinstance(self.repeat, int):
            raise TypeError("repeat must be an integer")
        if self.repeat < 1:
            raise ValueError("repeat must be a positive integer")
        if not isinstance(self.rubric_payload, Mapping):
            raise TypeError("rubric_payload must be a mapping")
        object.__setattr__(
            self, "rubric_payload", MappingProxyType(dict(self.rubric_payload))
        )
        if not isinstance(self.configuration, ScoringConfiguration):
            raise TypeError("configuration must be a ScoringConfiguration")
        if not isinstance(self.model, ModelIdentity):
            raise TypeError("model must be a ModelIdentity")
        if not isinstance(self.generation, GenerationConfig):
            raise TypeError("generation must be a GenerationConfig")


@dataclass(frozen=True)
class ExecutionAttempt:
    """One persisted backend call with raw response and optional validation."""

    attempt_number: int
    generation_attempt: int
    is_transport_retry: bool
    is_regeneration: bool
    backend_response: BackendResponse
    scoring_result: ScoringResult | None
    selected: bool = False
    backend_id: str | None = None

    def to_storage_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "attempt_number": self.attempt_number,
            "generation_attempt": self.generation_attempt,
            "is_transport_retry": self.is_transport_retry,
            "is_regeneration": self.is_regeneration,
            "backend_response": self.backend_response.to_private_dict(),
            "scoring_result": (
                self.scoring_result.to_private_dict()
                if self.scoring_result is not None
                else None
            ),
        }
        if self.backend_id is not None:
            payload["backend_id"] = self.backend_id
        return payload

    def to_private_dict(self) -> dict[str, Any]:
        return {
            **self.to_storage_dict(),
            "selected": self.selected,
        }

    def to_public_dict(self) -> dict[str, Any]:
        result = self.scoring_result
        response = self.backend_response
        failure_codes: dict[str, int] = {}
        if result is not None:
            for failure in result.all_failures:
                failure_codes[failure.code.value] = (
                    failure_codes.get(failure.code.value, 0) + 1
                )
        if response.failure is not None:
            failure_codes[response.failure.code] = (
                failure_codes.get(response.failure.code, 0) + 1
            )
        return {
            "attempt_number": self.attempt_number,
            "generation_attempt": self.generation_attempt,
            "is_transport_retry": self.is_transport_retry,
            "is_regeneration": self.is_regeneration,
            "selected": self.selected,
            "backend_id": self.backend_id,
            "backend_status": response.status.value,
            "backend_failure_code": (
                response.failure.code if response.failure is not None else None
            ),
            "input_tokens": response.input_tokens,
            "output_tokens": response.output_tokens,
            "latency_seconds": response.latency_seconds,
            "finish_reason": response.finish_reason,
            "score_eligible": (
                result.eligible_for_selection if result is not None else False
            ),
            "all_scores_available": (
                result.all_scores_available if result is not None else False
            ),
            "failure_code_counts": dict(sorted(failure_codes.items())),
        }

    @classmethod
    def from_storage_dict(
        cls, payload: Mapping[str, Any], *, selected: bool = False
    ) -> "ExecutionAttempt":
        result_payload = payload.get("scoring_result")
        scoring_result = (
            ScoringResult.from_dict(result_payload)
            if result_payload is not None
            else None
        )
        return cls(
            attempt_number=int(payload["attempt_number"]),
            generation_attempt=int(payload["generation_attempt"]),
            is_transport_retry=bool(payload["is_transport_retry"]),
            is_regeneration=bool(payload["is_regeneration"]),
            backend_response=BackendResponse.from_private_dict(
                payload["backend_response"]
            ),
            scoring_result=scoring_result,
            selected=selected,
            backend_id=payload.get("backend_id"),
        )


@dataclass(frozen=True)
class ScoringExecution:
    """Returned execution record with aggregate public and private views."""

    identity: ScoringRequestIdentity
    status: str
    completed: bool
    attempts: tuple[ExecutionAttempt, ...]
    selection: AttemptSelection | None
    selected_result: ScoringResult | None
    transport_retry_count: int
    regeneration_count: int
    backend_call_count: int
    terminal_failure: BackendFailure | None
    resumed: bool
    ambiguous_restart: bool
    built_prompt: BuiltPrompt | None = None

    @property
    def request_id(self) -> str:
        return self.identity.request_id

    @property
    def selected_attempt_number(self) -> int | None:
        if self.selected_result is None:
            return None
        for attempt in self.attempts:
            if attempt.selected:
                return attempt.attempt_number
        return self.selected_result.attempt

    def to_private_dict(self) -> dict[str, Any]:
        """Restricted full record including prompt, raw text and evidence."""
        return {
            "request_identity": self.identity.to_dict(),
            "status": self.status,
            "completed": self.completed,
            "resumed": self.resumed,
            "ambiguous_restart": self.ambiguous_restart,
            "backend_call_count": self.backend_call_count,
            "transport_retry_count": self.transport_retry_count,
            "regeneration_count": self.regeneration_count,
            "terminal_failure": (
                self.terminal_failure.to_dict()
                if self.terminal_failure is not None
                else None
            ),
            "prompt_messages": (
                self.built_prompt.messages
                if self.built_prompt is not None
                else None
            ),
            "attempts": [
                attempt.to_private_dict() for attempt in self.attempts
            ],
            "selection": (
                self.selection.to_dict(include_evidence_text=True)
                if self.selection is not None
                else None
            ),
            "selected_result": (
                self.selected_result.to_private_dict()
                if self.selected_result is not None
                else None
            ),
        }

    def to_public_dict(self) -> dict[str, Any]:
        """Aggregate-safe view: no essay ID, text, raw response or scores."""
        scoring_results = [
            attempt.scoring_result
            for attempt in self.attempts
            if attempt.scoring_result is not None
        ]
        aggregate = aggregate_public_summary(scoring_results)
        failure_codes: dict[str, int] = dict(
            aggregate["failure_code_counts"]
        )
        for attempt in self.attempts:
            failure = attempt.backend_response.failure
            if failure is not None:
                failure_codes[failure.code] = (
                    failure_codes.get(failure.code, 0) + 1
                )
        return {
            "request_id": self.request_id,
            "condition": self.identity.condition,
            "model_id": self.identity.model_id,
            "model_revision": self.identity.model_revision,
            "repeat": self.identity.repeat,
            "status": self.status,
            "completed": self.completed,
            "resumed": self.resumed,
            "ambiguous_restart": self.ambiguous_restart,
            "backend_call_count": self.backend_call_count,
            "transport_retry_count": self.transport_retry_count,
            "regeneration_count": self.regeneration_count,
            "attempt_count": len(self.attempts),
            "selected_attempt_number": self.selected_attempt_number,
            "selected_generation_attempt": (
                self.selected_result.attempt
                if self.selected_result is not None
                else None
            ),
            "score_eligible_attempt_count": aggregate["score_eligible_count"],
            "all_scores_available_count": aggregate[
                "all_scores_available_count"
            ],
            "all_evidence_valid_count": aggregate["all_evidence_valid_count"],
            "failure_code_counts": dict(sorted(failure_codes.items())),
            "terminal_failure": (
                {
                    "kind": self.terminal_failure.kind.value,
                    "code": self.terminal_failure.code,
                }
                if self.terminal_failure is not None
                else None
            ),
        }


@dataclass(frozen=True)
class _CallAction:
    generation_attempt: int
    is_transport_retry: bool
    is_regeneration: bool


@dataclass(frozen=True)
class _FinalizeSuccess:
    pass


@dataclass(frozen=True)
class _FinalizeFailure:
    pass


_FINALIZE_SUCCESS = _FinalizeSuccess()
_FINALIZE_FAILURE = _FinalizeFailure()


def _checkpoint_payload(
    *,
    request_id: str,
    status: str,
    completed: bool,
    selected_attempt: int | None,
    selected_generation_attempt: int | None,
    backend_call_count: int,
    transport_retry_count: int,
    regeneration_count: int,
    attempt_count: int,
    run_start_attempt_number: int,
    ambiguous_restart_count: int,
    configuration_sha256: str,
    generation_config_sha256: str,
    prompt_sha256: str,
    last_generation_attempt: int,
    terminal_failure: BackendFailure | None,
) -> dict[str, Any]:
    return {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "request_id": request_id,
        "status": status,
        "completed": completed,
        "selected_attempt": selected_attempt,
        "selected_generation_attempt": selected_generation_attempt,
        "backend_call_count": backend_call_count,
        "transport_retry_count": transport_retry_count,
        "regeneration_count": regeneration_count,
        "attempt_count": attempt_count,
        "run_start_attempt_number": run_start_attempt_number,
        "ambiguous_restart_count": ambiguous_restart_count,
        "configuration_sha256": configuration_sha256,
        "generation_config_sha256": generation_config_sha256,
        "prompt_sha256": prompt_sha256,
        "last_generation_attempt": last_generation_attempt,
        "terminal_failure_code": (
            terminal_failure.code if terminal_failure is not None else None
        ),
        "terminal_failure_kind": (
            terminal_failure.kind.value
            if terminal_failure is not None
            else None
        ),
    }


def _nonnegative_int(value: Any) -> bool:
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and value >= 0
    )


class ScoringOrchestrator:
    """Common execution workflow for full, names and shuffled conditions."""

    def __init__(
        self,
        backend: InferenceBackend,
        store: ScoringResultStore,
        *,
        max_transport_retries: int = 2,
        max_regenerations: int = 1,
        backoff: BackoffPolicy | Callable[[int], float] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        if not isinstance(backend, InferenceBackend):
            raise TypeError(
                "backend must implement the InferenceBackend protocol"
            )
        if not isinstance(store, ScoringResultStore):
            raise TypeError("store must be a ScoringResultStore")
        if (
            isinstance(max_transport_retries, bool)
            or max_transport_retries not in (0, 1, 2)
        ):
            raise ValueError("max_transport_retries must be 0, 1 or 2")
        if (
            isinstance(max_regenerations, bool)
            or max_regenerations not in (0, 1)
        ):
            raise ValueError("max_regenerations must be 0 or 1")
        policy = backoff if backoff is not None else BackoffPolicy()
        if isinstance(policy, BackoffPolicy):
            backoff_fn = policy.delay
        elif callable(policy):
            backoff_fn = policy
        else:
            raise TypeError("backoff must be a BackoffPolicy or callable")
        self.backend = backend
        self.store = store
        self.max_transport_retries = max_transport_retries
        self.max_regenerations = max_regenerations
        self._backoff = backoff_fn
        self._sleep = sleep_fn if sleep_fn is not None else time.sleep
        self.sleep_calls: list[float] = []

    # ------------------------------------------------------------------
    # Preparation and verification
    # ------------------------------------------------------------------
    def _prepare(
        self, request: ScoringRequest
    ) -> tuple[
        ScoringRequestIdentity,
        BuiltPrompt,
        BackendRequest,
        dict[str, Any],
    ]:
        if not isinstance(request, ScoringRequest):
            raise TypeError("request must be a ScoringRequest")
        configuration = request.configuration
        validate_scoring_configuration(configuration)
        if request.condition not in CONDITIONS:
            raise RubricValidationError(
                f"Unknown experimental condition {request.condition!r}; "
                f"expected one of {CONDITIONS}"
            )
        expected_payload_sha256 = configuration.condition_payload_sha256[
            request.condition
        ]
        actual_payload_sha256 = configuration.verify_payload(
            request.condition, request.rubric_payload
        )
        if actual_payload_sha256 != expected_payload_sha256:
            raise RubricValidationError(
                f"{request.condition} condition payload SHA-256 mismatch before "
                f"backend execution: expected {expected_payload_sha256}, "
                f"got {actual_payload_sha256}"
            )
        built_prompt = build_prompt(
            essay_text=request.essay_text,
            writing_prompt=request.writing_prompt,
            condition=request.condition,
            rubric_payload=request.rubric_payload,
        )
        if built_prompt.rubric_payload_sha256 != expected_payload_sha256:
            raise RubricValidationError(
                "Built prompt payload SHA-256 differs from verified condition hash"
            )
        if (
            built_prompt.system_instruction_sha256
            != configuration.system_instruction_sha256
            or built_prompt.user_message_template_sha256
            != configuration.user_message_template_sha256
            or built_prompt.response_specification_sha256
            != configuration.response_specification_sha256
        ):
            raise RubricValidationError(
                "Built prompt contract hashes differ from scoring configuration"
            )
        messages = tuple(messages_from_dicts(built_prompt.messages))
        backend_request = BackendRequest(
            messages=messages,
            model=request.model,
            generation=request.generation,
        )
        identity = build_scoring_request_identity(
            dataset_version=request.dataset_version,
            essay_id=request.essay_id,
            essay_text=request.essay_text,
            model=request.model,
            condition=request.condition,
            repeat=request.repeat,
            configuration=configuration,
            generation=request.generation,
            prompt_messages=messages,
        )
        if identity.prompt_sha256 != backend_request.messages_sha256():
            raise RubricValidationError("Request identity prompt hash mismatch")
        manifest = {
            "configuration_sha256": configuration.configuration_sha256,
            "generation_config_sha256": request.generation.configuration_sha256(),
            "prompt_sha256": identity.prompt_sha256,
            "condition": request.condition,
            "rubric_payload_sha256": actual_payload_sha256,
            "model": request.model.to_dict(),
            "generation": request.generation.to_dict(),
            "prompt_messages": built_prompt.messages,
            "essay_text_sha256": identity.essay_text_sha256,
            "backend_id": self.backend.backend_id,
        }
        return identity, built_prompt, backend_request, manifest

    def _verify_existing_manifest(
        self,
        identity: ScoringRequestIdentity,
        manifest: Mapping[str, Any],
        *,
        request: ScoringRequest,
    ) -> None:
        if not self.store.request_exists(identity.request_id):
            return
        loaded = self.store.load_request(identity.request_id)
        if loaded is None:
            raise CorruptedCheckpointError(
                "Request directory exists without request.json"
            )
        expected_identity = identity.to_dict()
        if loaded.get("identity") != expected_identity:
            raise ConfigurationMismatchError(
                "Stored request identity does not match the resumed request"
            )
        for key in (
            "configuration_sha256",
            "generation_config_sha256",
            "prompt_sha256",
            "condition",
            "rubric_payload_sha256",
        ):
            if loaded.get(key) != manifest.get(key):
                raise ConfigurationMismatchError(
                    f"Stored request {key} does not match the resumed request"
                )
        if loaded.get("model") != manifest.get("model"):
            raise ConfigurationMismatchError(
                "Stored model identity does not match the resumed request"
            )
        if loaded.get("generation") != manifest.get("generation"):
            raise ConfigurationMismatchError(
                "Stored effective generation configuration does not match"
            )
        if request.condition != loaded.get("condition"):
            raise ConfigurationMismatchError(
                "Stored condition does not match the resumed request"
            )

    # ------------------------------------------------------------------
    # State helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _attempt_numbers(attempts: Sequence[Mapping[str, Any]]) -> set[int]:
        return {int(attempt["attempt_number"]) for attempt in attempts}

    def _reconcile_checkpoint(
        self,
        checkpoint: dict[str, Any],
        attempts: Sequence[Mapping[str, Any]],
        *,
        inflight: Mapping[str, Any] | None = None,
    ) -> None:
        """Bring checkpoint totals up to at least the persisted truth."""
        attempt_retries = sum(
            1 for attempt in attempts if bool(attempt.get("is_transport_retry"))
        )
        attempt_regens = sum(
            1 for attempt in attempts if bool(attempt.get("is_regeneration"))
        )
        attempt_generations = [
            int(attempt["generation_attempt"]) for attempt in attempts
        ]
        checkpoint["attempt_count"] = len(attempts)
        checkpoint["backend_call_count"] = max(
            int(checkpoint.get("backend_call_count", 0)),
            len(attempts),
        )
        checkpoint["transport_retry_count"] = max(
            int(checkpoint.get("transport_retry_count", 0)),
            attempt_retries,
        )
        checkpoint["regeneration_count"] = max(
            int(checkpoint.get("regeneration_count", 0)),
            attempt_regens,
        )
        checkpoint["last_generation_attempt"] = max(
            int(checkpoint.get("last_generation_attempt", 0) or 0),
            max(attempt_generations, default=0),
        )
        checkpoint["run_start_attempt_number"] = max(
            int(checkpoint.get("run_start_attempt_number", 1)), 1
        )
        checkpoint["ambiguous_restart_count"] = max(
            int(checkpoint.get("ambiguous_restart_count", 0)), 0
        )
        if inflight is not None:
            for counter in (
                "backend_call_count",
                "transport_retry_count",
                "regeneration_count",
            ):
                value = inflight.get(counter)
                if _nonnegative_int(value):
                    checkpoint[counter] = max(
                        int(checkpoint[counter]), int(value)
                    )
            generation = inflight.get("generation_attempt")
            if _nonnegative_int(generation):
                checkpoint["last_generation_attempt"] = max(
                    int(checkpoint["last_generation_attempt"]), int(generation)
                )

    def _determine_action(
        self,
        attempts: Sequence[Mapping[str, Any]],
        checkpoint: Mapping[str, Any],
    ) -> _CallAction | _FinalizeSuccess | _FinalizeFailure:
        if not attempts:
            return _CallAction(
                generation_attempt=1,
                is_transport_retry=False,
                is_regeneration=False,
            )
        last = attempts[-1]
        response_payload = last["backend_response"]
        status = ExecutionStatus(response_payload["status"])
        generation_attempt = int(last["generation_attempt"])
        scoring_payload = last.get("scoring_result")
        scoring_result = (
            ScoringResult.from_dict(scoring_payload)
            if scoring_payload is not None
            else None
        )

        if status is ExecutionStatus.SUCCESS:
            if (
                scoring_result is not None
                and scoring_result.eligible_for_selection
            ):
                return _FINALIZE_SUCCESS
            if (
                scoring_result is not None
                and scoring_result.retry_eligible
                and int(checkpoint["regeneration_count"])
                < self.max_regenerations
            ):
                return _CallAction(
                    generation_attempt=generation_attempt + 1,
                    is_transport_retry=False,
                    is_regeneration=True,
                )
            return _FINALIZE_FAILURE

        if status is ExecutionStatus.TRUNCATION:
            if (
                int(checkpoint["regeneration_count"])
                < self.max_regenerations
            ):
                return _CallAction(
                    generation_attempt=generation_attempt + 1,
                    is_transport_retry=False,
                    is_regeneration=True,
                )
            return _FINALIZE_FAILURE

        if status is ExecutionStatus.TRANSIENT_FAILURE:
            if (
                int(checkpoint["transport_retry_count"])
                < self.max_transport_retries
            ):
                return _CallAction(
                    generation_attempt=generation_attempt,
                    is_transport_retry=True,
                    is_regeneration=False,
                )
            return _FINALIZE_FAILURE

        # Permanent and resource failures are terminal and never retried.
        return _FINALIZE_FAILURE

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------
    def execute(
        self,
        request: ScoringRequest,
        *,
        allow_ambiguous_restart: bool = False,
    ) -> ScoringExecution:
        """Run or resume the complete workflow for one scoring request."""
        identity, built_prompt, backend_request, manifest = self._prepare(
            request
        )
        request_id = identity.request_id
        self._verify_existing_manifest(identity, manifest, request=request)

        resumed = self.store.request_exists(request_id)
        ambiguous_restart = False
        attempts: list[dict[str, Any]] = []

        if not resumed:
            self.store.initialize_request(identity, manifest)
            checkpoint = _checkpoint_payload(
                request_id=request_id,
                status="in_progress",
                completed=False,
                selected_attempt=None,
                selected_generation_attempt=None,
                backend_call_count=0,
                transport_retry_count=0,
                regeneration_count=0,
                attempt_count=0,
                run_start_attempt_number=1,
                ambiguous_restart_count=0,
                configuration_sha256=identity.scoring_configuration_sha256,
                generation_config_sha256=identity.generation_config_sha256,
                prompt_sha256=identity.prompt_sha256,
                last_generation_attempt=0,
                terminal_failure=None,
            )
            self.store.write_checkpoint(request_id, checkpoint)
        else:
            self.store.initialize_request(identity, manifest)
            loaded_checkpoint = self.store.load_checkpoint(request_id)
            if loaded_checkpoint is None:
                raise CorruptedCheckpointError(
                    "Request directory exists without checkpoint.json"
                )
            checkpoint = dict(loaded_checkpoint)
            for key, expected in (
                (
                    "configuration_sha256",
                    identity.scoring_configuration_sha256,
                ),
                ("generation_config_sha256", identity.generation_config_sha256),
                ("prompt_sha256", identity.prompt_sha256),
            ):
                stored_hash = checkpoint.get(key)
                if stored_hash is not None and stored_hash != expected:
                    raise ConfigurationMismatchError(
                        f"Stored checkpoint {key} does not match the resumed request"
                    )
            attempts = self.store.load_attempts(request_id)
            inflight = self.store.load_inflight(request_id)

            if checkpoint["completed"]:
                if inflight is not None:
                    if int(inflight.get("attempt_number", -1)) not in self._attempt_numbers(
                        attempts
                    ):
                        raise CorruptedCheckpointError(
                            "Completed request has an unresolved inflight marker"
                        )
                    self.store.clear_inflight(request_id)
                self.store.verify_checkpoint_integrity(request_id)
                return self._completed_from_store(
                    identity=identity,
                    built_prompt=built_prompt,
                    checkpoint=checkpoint,
                    resumed=True,
                    ambiguous_restart=False,
                )

            if checkpoint["status"] == "failed":
                if inflight is not None:
                    if int(inflight.get("attempt_number", -1)) not in self._attempt_numbers(
                        attempts
                    ):
                        raise CorruptedCheckpointError(
                            "Failed request has an unresolved inflight marker"
                        )
                    self.store.clear_inflight(request_id)
                self.store.verify_checkpoint_integrity(request_id)
                return self._failed_from_store(
                    identity=identity,
                    built_prompt=built_prompt,
                    checkpoint=checkpoint,
                    request_id=request_id,
                    resumed=True,
                    ambiguous_restart=False,
                )

            persisted_count = int(checkpoint["attempt_count"])
            if len(attempts) < persisted_count:
                raise CorruptedCheckpointError(
                    "Checkpoint attempt_count exceeds persisted attempts"
                )
            if len(attempts) > persisted_count + 1:
                raise CorruptedCheckpointError(
                    "Persisted attempts exceed checkpoint attempt_count by more than one"
                )

            if inflight is not None:
                inflight_number = int(inflight.get("attempt_number", -1))
                if inflight_number not in self._attempt_numbers(attempts):
                    # The external call may or may not have completed. Never
                    # claim exactly-once inference or guess the outcome.
                    if not allow_ambiguous_restart:
                        checkpoint["status"] = "interrupted"
                        checkpoint["completed"] = False
                        self._reconcile_checkpoint(
                            checkpoint, attempts, inflight=inflight
                        )
                        checkpoint["status"] = "interrupted"
                        self.store.write_checkpoint(request_id, checkpoint)
                        raise AmbiguousRequestError(
                            "Previous backend call was interrupted with unknown "
                            "completion status (request_id="
                            f"{request_id}); pass allow_ambiguous_restart=True "
                            "to explicitly abandon the unconfirmed call"
                        )
                    self.store.archive_inflight(request_id, inflight)
                    self.store.clear_inflight(request_id)
                    ambiguous_restart = True
                    self._reconcile_checkpoint(
                        checkpoint, attempts, inflight=inflight
                    )
                    checkpoint["ambiguous_restart_count"] = (
                        int(checkpoint["ambiguous_restart_count"]) + 1
                    )
                    checkpoint["run_start_attempt_number"] = len(attempts) + 1
                    checkpoint["status"] = "in_progress"
                    checkpoint["completed"] = False
                    checkpoint["selected_attempt"] = None
                    checkpoint["selected_generation_attempt"] = None
                    checkpoint["terminal_failure_code"] = None
                    checkpoint["terminal_failure_kind"] = None
                    self.store.write_checkpoint(request_id, checkpoint)
                else:
                    # Confirmed attempt record; clear the stale marker and
                    # reconcile any checkpoint fields that lagged the write.
                    self._reconcile_checkpoint(
                        checkpoint, attempts, inflight=inflight
                    )
                    checkpoint["status"] = "in_progress"
                    self.store.write_checkpoint(request_id, checkpoint)
                    self.store.clear_inflight(request_id)
            else:
                self._reconcile_checkpoint(checkpoint, attempts)
                checkpoint["status"] = "in_progress"
                self.store.write_checkpoint(request_id, checkpoint)

        # Bounded execution loop driven by persisted attempts.
        while True:
            action = self._determine_action(attempts, checkpoint)
            if action is _FINALIZE_SUCCESS or isinstance(
                action, _FinalizeSuccess
            ):
                return self._finalize_success(
                    identity=identity,
                    built_prompt=built_prompt,
                    checkpoint=checkpoint,
                    attempts=attempts,
                    request_id=request_id,
                    resumed=resumed,
                    ambiguous_restart=ambiguous_restart,
                )
            if action is _FINALIZE_FAILURE or isinstance(
                action, _FinalizeFailure
            ):
                return self._finalize_failure(
                    identity=identity,
                    built_prompt=built_prompt,
                    checkpoint=checkpoint,
                    attempts=attempts,
                    request_id=request_id,
                    resumed=resumed,
                    ambiguous_restart=ambiguous_restart,
                )
            assert isinstance(action, _CallAction)
            if action.generation_attempt > self.max_regenerations + 1:
                raise CorruptedCheckpointError(
                    "Scoring generation attempt exceeds regeneration budget"
                )
            next_attempt_number = len(attempts) + 1
            if action.is_transport_retry:
                retry_number = int(checkpoint["transport_retry_count"]) + 1
                if retry_number > self.max_transport_retries:
                    raise ScoringStorageError(
                        "Transport retry budget exceeded before call"
                    )
                self._sleep_with_backoff(retry_number)
            backend_call_count = int(checkpoint["backend_call_count"]) + 1
            transport_retry_count = int(
                checkpoint["transport_retry_count"]
            ) + int(action.is_transport_retry)
            regeneration_count = int(checkpoint["regeneration_count"]) + int(
                action.is_regeneration
            )
            if transport_retry_count > self.max_transport_retries:
                raise ScoringStorageError(
                    "Transport retry budget exceeded before call"
                )
            if regeneration_count > self.max_regenerations:
                raise ScoringStorageError(
                    "Regeneration budget exceeded before call"
                )
            inflight_payload = {
                "attempt_number": next_attempt_number,
                "generation_attempt": action.generation_attempt,
                "is_transport_retry": action.is_transport_retry,
                "is_regeneration": action.is_regeneration,
                "backend_call_count": backend_call_count,
                "transport_retry_count": transport_retry_count,
                "regeneration_count": regeneration_count,
                "prompt_sha256": identity.prompt_sha256,
                "generation_config_sha256": identity.generation_config_sha256,
                "backend_id": self.backend.backend_id,
            }
            self.store.write_inflight(request_id, inflight_payload)
            checkpoint.update(
                {
                    "status": "in_progress",
                    "completed": False,
                    "selected_attempt": None,
                    "selected_generation_attempt": None,
                    "backend_call_count": backend_call_count,
                    "transport_retry_count": transport_retry_count,
                    "regeneration_count": regeneration_count,
                    "attempt_count": len(attempts),
                    "last_generation_attempt": action.generation_attempt,
                    "terminal_failure_code": None,
                    "terminal_failure_kind": None,
                }
            )
            self.store.write_checkpoint(request_id, checkpoint)

            try:
                backend_response = self.backend.generate(backend_request)
            except Exception as exc:
                # The call was initiated and completion is unknown; preserve
                # the marker and counters, then surface an explicit failure.
                checkpoint["status"] = "interrupted"
                self.store.write_checkpoint(request_id, checkpoint)
                raise ScoringInterruptedError(
                    "Backend execution interrupted with unknown completion "
                    f"status (request_id={request_id})"
                ) from exc

            if not isinstance(backend_response, BackendResponse):
                raise TypeError("backend.generate must return a BackendResponse")

            scoring_result: ScoringResult | None = None
            if backend_response.status is ExecutionStatus.SUCCESS:
                scoring_result = score_response(
                    response_text=backend_response.raw_text or "",
                    essay_text=request.essay_text,
                    condition=request.condition,
                    rubric_payload=request.rubric_payload,
                    configuration=request.configuration,
                    attempt=action.generation_attempt,
                )
            elif backend_response.status is ExecutionStatus.TRUNCATION:
                base_result = score_response(
                    response_text=backend_response.usable_text or "",
                    essay_text=request.essay_text,
                    condition=request.condition,
                    rubric_payload=request.rubric_payload,
                    configuration=request.configuration,
                    attempt=action.generation_attempt,
                )
                scoring_result = base_result.with_additional_failures(
                    (
                        make_failure(
                            FailureCode.TRUNCATED_RESPONSE,
                            "Backend response was truncated before completion; "
                            "truncated output is not used for scoring",
                            details={
                                "finish_reason": backend_response.finish_reason
                            },
                        ),
                    )
                )

            attempt = ExecutionAttempt(
                attempt_number=next_attempt_number,
                generation_attempt=action.generation_attempt,
                is_transport_retry=action.is_transport_retry,
                is_regeneration=action.is_regeneration,
                backend_response=backend_response,
                scoring_result=scoring_result,
                backend_id=self.backend.backend_id,
            )
            attempt_payload = attempt.to_storage_dict()
            self.store.write_attempt(
                request_id, next_attempt_number, attempt_payload
            )
            attempts.append(attempt_payload)
            checkpoint.update(
                {
                    "status": "in_progress",
                    "completed": False,
                    "attempt_count": len(attempts),
                    "last_generation_attempt": action.generation_attempt,
                }
            )
            self.store.write_checkpoint(request_id, checkpoint)
            self.store.clear_inflight(request_id)

    # ------------------------------------------------------------------
    # Execution helpers
    # ------------------------------------------------------------------
    def run(
        self,
        request: ScoringRequest,
        *,
        allow_ambiguous_restart: bool = False,
    ) -> ScoringExecution:
        """Alias for :meth:`execute`."""
        return self.execute(
            request, allow_ambiguous_restart=allow_ambiguous_restart
        )

    def _sleep_with_backoff(self, retry_number: int) -> None:
        delay = self._backoff(retry_number)
        if (
            isinstance(delay, bool)
            or not isinstance(delay, (int, float))
            or not math.isfinite(delay)
            or delay < 0
        ):
            raise ValueError(
                "backoff function must return a finite nonnegative delay"
            )
        self.sleep_calls.append(float(delay))
        if delay > 0:
            self._sleep(float(delay))

    def _scoring_results(
        self, attempts: Sequence[Mapping[str, Any]]
    ) -> list[ScoringResult]:
        results: list[ScoringResult] = []
        for payload in attempts:
            scoring_payload = payload.get("scoring_result")
            if scoring_payload is not None:
                results.append(ScoringResult.from_dict(scoring_payload))
        return results

    def _selection_for(
        self, results: Sequence[ScoringResult]
    ) -> AttemptSelection | None:
        if not results:
            return None
        contiguous = [
            result.attempt == index
            for index, result in enumerate(results, start=1)
        ]
        if (
            len(results) <= self.max_regenerations + 1
            and all(contiguous)
        ):
            return select_first_eligible_attempt(
                list(results), max_attempts=self.max_regenerations + 1
            )
        selected = next(
            (
                result
                for result in results
                if result.eligible_for_selection
            ),
            None,
        )
        return AttemptSelection(
            selected=selected,
            attempts=tuple(results),
            first_attempt_valid=results[0].eligible_for_selection,
            recovered=selected is not None and selected.attempt > 1,
            exhausted=(
                selected is None
                and len(results) >= self.max_regenerations + 1
            ),
        )

    def _attempts_with_selection(
        self,
        attempts: Sequence[Mapping[str, Any]],
        *,
        selected_attempt_number: int | None,
    ) -> tuple[ExecutionAttempt, ...]:
        return tuple(
            ExecutionAttempt.from_storage_dict(
                payload,
                selected=(
                    selected_attempt_number is not None
                    and int(payload["attempt_number"])
                    == selected_attempt_number
                ),
            )
            for payload in attempts
        )

    def _build_execution(
        self,
        *,
        identity: ScoringRequestIdentity,
        built_prompt: BuiltPrompt,
        status: str,
        attempts: tuple[ExecutionAttempt, ...],
        selection: AttemptSelection | None,
        selected_result: ScoringResult | None,
        transport_retry_count: int,
        regeneration_count: int,
        backend_call_count: int,
        terminal_failure: BackendFailure | None,
        resumed: bool,
        ambiguous_restart: bool,
    ) -> ScoringExecution:
        return ScoringExecution(
            identity=identity,
            status=status,
            completed=status == "completed",
            attempts=attempts,
            selection=selection,
            selected_result=selected_result,
            transport_retry_count=transport_retry_count,
            regeneration_count=regeneration_count,
            backend_call_count=backend_call_count,
            terminal_failure=terminal_failure,
            resumed=resumed,
            ambiguous_restart=ambiguous_restart,
            built_prompt=built_prompt,
        )

    def _finalize_success(
        self,
        *,
        identity: ScoringRequestIdentity,
        built_prompt: BuiltPrompt,
        checkpoint: dict[str, Any],
        attempts: Sequence[Mapping[str, Any]],
        request_id: str,
        resumed: bool,
        ambiguous_restart: bool,
    ) -> ScoringExecution:
        results = self._scoring_results(attempts)
        selection = self._selection_for(results)
        if selection is None or selection.selected is None:
            raise ScoringStorageError(
                "Attempted to finalize completion without an eligible result"
            )
        selected = selection.selected
        selected_attempt_number: int | None = None
        for payload in attempts:
            scoring_payload = payload.get("scoring_result")
            if scoring_payload is None:
                continue
            result = ScoringResult.from_dict(scoring_payload)
            if result == selected and result.eligible_for_selection:
                selected_attempt_number = int(payload["attempt_number"])
                break
        if selected_attempt_number is None:
            raise ScoringStorageError(
                "Eligible scoring result has no persisted attempt record"
            )
        result_document = {
            "request_id": request_id,
            "identity": identity.to_dict(),
            "selected_attempt_number": selected_attempt_number,
            "selected_generation_attempt": selected.attempt,
            "result": selected.to_private_dict(),
        }
        self.store.write_result(request_id, result_document)
        checkpoint.update(
            {
                "status": "completed",
                "completed": True,
                "selected_attempt": selected_attempt_number,
                "selected_generation_attempt": selected.attempt,
                "attempt_count": len(attempts),
                "terminal_failure_code": None,
                "terminal_failure_kind": None,
            }
        )
        self.store.write_checkpoint(request_id, checkpoint)
        built_attempts = self._attempts_with_selection(
            attempts, selected_attempt_number=selected_attempt_number
        )
        return self._build_execution(
            identity=identity,
            built_prompt=built_prompt,
            status="completed",
            attempts=built_attempts,
            selection=selection,
            selected_result=selected,
            transport_retry_count=int(checkpoint["transport_retry_count"]),
            regeneration_count=int(checkpoint["regeneration_count"]),
            backend_call_count=int(checkpoint["backend_call_count"]),
            terminal_failure=None,
            resumed=resumed,
            ambiguous_restart=ambiguous_restart,
        )

    def _derive_terminal_failure(
        self, attempts: Sequence[Mapping[str, Any]]
    ) -> BackendFailure:
        if not attempts:
            return BackendFailure(
                kind=FailureKind.PERMANENT,
                code="no_eligible_attempt",
                message="No eligible scoring attempt was produced",
            )
        last = attempts[-1]
        response_payload = last["backend_response"]
        status = ExecutionStatus(response_payload["status"])
        if status in {
            ExecutionStatus.TRANSIENT_FAILURE,
            ExecutionStatus.PERMANENT_FAILURE,
            ExecutionStatus.TRUNCATION,
            ExecutionStatus.RESOURCE_FAILURE,
        }:
            failure_payload = response_payload.get("failure")
            if failure_payload is not None:
                return BackendFailure(
                    kind=FailureKind(str(failure_payload["kind"])),
                    code=str(failure_payload["code"]),
                    message=str(
                        failure_payload.get(
                            "message", "Backend execution did not succeed"
                        )
                    ),
                )
        scoring_payload = last.get("scoring_result")
        if scoring_payload is not None:
            result = ScoringResult.from_dict(scoring_payload)
            if result.all_failures:
                code = result.failure_codes[0]
                if FailureCode.TRUNCATED_RESPONSE.value in result.failure_codes:
                    code = FailureCode.TRUNCATED_RESPONSE.value
                kind = (
                    FailureKind.TRUNCATION
                    if any(
                        failure.category is FailureCategory.TRUNCATION
                        for failure in result.all_failures
                    )
                    else FailureKind.PERMANENT
                )
                return BackendFailure(
                    kind=kind,
                    code=code,
                    message="No numerically eligible scoring attempt after retries",
                )
        return BackendFailure(
            kind=FailureKind.PERMANENT,
            code="no_eligible_attempt",
            message="No numerically eligible scoring attempt was produced",
        )

    def _finalize_failure(
        self,
        *,
        identity: ScoringRequestIdentity,
        built_prompt: BuiltPrompt,
        checkpoint: dict[str, Any],
        attempts: Sequence[Mapping[str, Any]],
        request_id: str,
        resumed: bool,
        ambiguous_restart: bool,
    ) -> ScoringExecution:
        results = self._scoring_results(attempts)
        selection = self._selection_for(results)
        terminal_failure = self._derive_terminal_failure(attempts)
        checkpoint.update(
            {
                "status": "failed",
                "completed": False,
                "selected_attempt": None,
                "selected_generation_attempt": None,
                "attempt_count": len(attempts),
                "terminal_failure_code": terminal_failure.code,
                "terminal_failure_kind": terminal_failure.kind.value,
            }
        )
        self.store.write_checkpoint(request_id, checkpoint)
        built_attempts = self._attempts_with_selection(
            attempts, selected_attempt_number=None
        )
        return self._build_execution(
            identity=identity,
            built_prompt=built_prompt,
            status="failed",
            attempts=built_attempts,
            selection=selection,
            selected_result=None,
            transport_retry_count=int(checkpoint["transport_retry_count"]),
            regeneration_count=int(checkpoint["regeneration_count"]),
            backend_call_count=int(checkpoint["backend_call_count"]),
            terminal_failure=terminal_failure,
            resumed=resumed,
            ambiguous_restart=ambiguous_restart,
        )

    def _completed_from_store(
        self,
        *,
        identity: ScoringRequestIdentity,
        built_prompt: BuiltPrompt,
        checkpoint: Mapping[str, Any],
        resumed: bool,
        ambiguous_restart: bool,
    ) -> ScoringExecution:
        request_id = identity.request_id
        result_document = self.store.load_result(request_id)
        selected_result = ScoringResult.from_dict(result_document["result"])
        if not selected_result.eligible_for_selection:
            raise CorruptedCheckpointError(
                "Stored completed result is not score-eligible"
            )
        persisted_attempts = self.store.load_attempts(request_id)
        selected_attempt_number = checkpoint.get("selected_attempt")
        attempts = self._attempts_with_selection(
            persisted_attempts,
            selected_attempt_number=selected_attempt_number,
        )
        results = [
            attempt.scoring_result
            for attempt in attempts
            if attempt.scoring_result is not None
        ]
        selection = self._selection_for(results)
        return self._build_execution(
            identity=identity,
            built_prompt=built_prompt,
            status="completed",
            attempts=attempts,
            selection=selection,
            selected_result=selected_result,
            transport_retry_count=int(checkpoint["transport_retry_count"]),
            regeneration_count=int(checkpoint["regeneration_count"]),
            backend_call_count=int(checkpoint["backend_call_count"]),
            terminal_failure=None,
            resumed=resumed,
            ambiguous_restart=ambiguous_restart,
        )

    def _failed_from_store(
        self,
        *,
        identity: ScoringRequestIdentity,
        built_prompt: BuiltPrompt,
        checkpoint: Mapping[str, Any],
        request_id: str,
        resumed: bool,
        ambiguous_restart: bool,
    ) -> ScoringExecution:
        persisted_attempts = self.store.load_attempts(request_id)
        attempts = self._attempts_with_selection(
            persisted_attempts, selected_attempt_number=None
        )
        results = [
            attempt.scoring_result
            for attempt in attempts
            if attempt.scoring_result is not None
        ]
        selection = self._selection_for(results)
        terminal_kind = checkpoint.get("terminal_failure_kind")
        terminal_code = checkpoint.get("terminal_failure_code")
        terminal_failure = None
        if terminal_kind is not None and terminal_code is not None:
            terminal_failure = BackendFailure(
                kind=FailureKind(str(terminal_kind)),
                code=str(terminal_code),
                message="Request failed; see private attempt records",
            )
        return self._build_execution(
            identity=identity,
            built_prompt=built_prompt,
            status="failed",
            attempts=attempts,
            selection=selection,
            selected_result=None,
            transport_retry_count=int(checkpoint["transport_retry_count"]),
            regeneration_count=int(checkpoint["regeneration_count"]),
            backend_call_count=int(checkpoint["backend_call_count"]),
            terminal_failure=terminal_failure,
            resumed=resumed,
            ambiguous_restart=ambiguous_restart,
        )
