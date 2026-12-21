"""Synthetic GPU model benchmarking integrated with T03 scoring storage.

For each deterministic batch cell the runner:

1. persists an ``inflight`` marker under the worker's private store;
2. invokes the real backend's batch generation once and measures wall time;
3. persists staged private responses atomically (raw text never public);
4. replays each response through the existing ``ScoringOrchestrator`` for the
   exact same request identity, parsing, validation, retry/regeneration,
   persistence and checkpoint semantics;
5. persists per-request progress and the completed cell metrics.

Crash recovery never repeats a batch call whose staged responses exist. An
uncertain in-flight batch call fails closed unless explicitly restarted with
``allow_ambiguous_restart=True``, which archives the marker and records the
ambiguity. No model weights are loaded and no held-out data are accepted.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from aes.backends.base import (
    BackendRequest,
    BackendResponse,
    ExecutionStatus,
    GenerationConfig,
    InferenceBackend,
    ModelIdentity,
    messages_from_dicts,
)
from aes.backends.hf_models import ModelSpec, get_model_spec
from aes.benchmark.environment import capture_environment
from aes.benchmark.metrics import merge_memory_peaks, normalize_memory_snapshot
from aes.benchmark.plan import (
    BenchmarkPlan,
    BenchmarkPlanError,
    assert_held_out_execution_disabled,
    assert_synthetic_only,
    cell_id_for,
)
from aes.benchmark.replay import ReplayBackend, backend_request_key
from aes.benchmark.state import (
    BenchmarkAmbiguousRecoveryError,
    BenchmarkStateCorruptionError,
    BenchmarkStateError,
    BenchmarkStateStore,
    validate_safe_component,
)
from aes.benchmark.synthetic import (
    SYNTHETIC_DATASET_VERSION,
    SyntheticBenchmarkContext,
    build_synthetic_context,
)
from aes.prompts.builder import build_prompt
from aes.scoring import (
    BackoffPolicy,
    ScoringOrchestrator,
    ScoringRequest,
    ScoringResultStore,
    build_scoring_request_identity,
)

CELL_RESULT_SCHEMA_VERSION = "aes.benchmark_cell.v1"
STAGED_RESPONSES_SCHEMA_VERSION = "aes.benchmark_staged_responses.v1"
WORKER_MANIFEST_SCHEMA_VERSION = "aes.benchmark_worker_manifest.v1"
WORKER_SUMMARY_SCHEMA_VERSION = "aes.benchmark_worker_summary.v1"


class BenchmarkRunnerError(RuntimeError):
    """Base benchmark runner error with sanitized diagnostics."""


class BenchmarkBackendInvocationError(BenchmarkRunnerError):
    """The batch backend call raised or returned malformed responses."""

    def __init__(self, code: str, message: str, *, exception_type: str | None = None) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message
        self.exception_type = exception_type


class BenchmarkCompletenessError(BenchmarkRunnerError):
    """Observed benchmark state does not match the planned cell/request set."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def _runtime_payload(backend: InferenceBackend) -> dict[str, Any] | None:
    runtime = getattr(backend, "runtime_config", None)
    if runtime is None:
        return None
    to_dict = getattr(runtime, "to_dict", None)
    if callable(to_dict):
        payload = to_dict()
        if isinstance(payload, Mapping):
            return _plain(payload)
    if isinstance(runtime, Mapping):
        return _plain(runtime)
    return None


def _runtime_identity_sha256(backend: InferenceBackend) -> str | None:
    runtime = getattr(backend, "runtime_config", None)
    function = getattr(runtime, "configuration_sha256", None)
    if callable(function):
        return str(function())
    return None


def _backend_memory_snapshot(backend: InferenceBackend) -> dict[str, Any]:
    function = getattr(backend, "memory_snapshot", None)
    if callable(function):
        try:
            snapshot = function()
        except Exception:
            return {}
        if isinstance(snapshot, Mapping):
            return normalize_memory_snapshot(snapshot)
    return {}


def _reset_backend_peak(backend: InferenceBackend) -> None:
    function = getattr(backend, "reset_peak_memory", None)
    if callable(function):
        try:
            function()
        except Exception:
            return


@dataclass(frozen=True)
class BenchmarkRunOutcome:
    """Result of one worker invocation (resume-safe summary)."""

    worker_root: Path
    run_id: str
    model_key: str
    execution_mode: str
    worker_index: int
    worker_count: int
    expected_cell_count: int
    cells_executed_this_invocation: int
    cells_skipped_completed_this_invocation: int
    ambiguous_restarts_this_invocation: int
    cells_completed_total: int
    summary: Mapping[str, Any]

    def to_public_dict(self) -> dict[str, Any]:
        """Sanitized CLI status without private filesystem paths or raw data."""
        return {
            "status": "worker_completed",
            "run_id": self.run_id,
            "model_key": self.model_key,
            "execution_mode": self.execution_mode,
            "worker_index": self.worker_index,
            "worker_count": self.worker_count,
            "expected_cell_count": self.expected_cell_count,
            "cells_executed_this_invocation": self.cells_executed_this_invocation,
            "cells_skipped_completed_this_invocation": (
                self.cells_skipped_completed_this_invocation
            ),
            "ambiguous_restarts_this_invocation": (
                self.ambiguous_restarts_this_invocation
            ),
            "cells_completed_total": self.cells_completed_total,
            "synthetic_only": True,
            "held_out_execution_authorized": False,
        }


class BenchmarkRunner:
    """Run or resume one synthetic model benchmark worker."""

    def __init__(
        self,
        *,
        plan: BenchmarkPlan,
        backend: InferenceBackend,
        private_root: str | Path,
        run_id: str,
        context: SyntheticBenchmarkContext | None = None,
        environment: Mapping[str, Any] | None = None,
        protocol_path: str | Path | None = None,
        allow_ambiguous_restart: bool = False,
        orchestrator_backoff: BackoffPolicy | None = None,
        sleep_fn: Any | None = None,
    ) -> None:
        if not isinstance(plan, BenchmarkPlan):
            raise TypeError("plan must be a BenchmarkPlan")
        if not isinstance(backend, InferenceBackend):
            raise TypeError("backend must implement InferenceBackend")
        assert_held_out_execution_disabled(protocol_path)
        validate_safe_component(run_id, "run_id")
        self.plan = plan
        self.backend = backend
        self.run_id = run_id
        self.allow_ambiguous_restart = bool(allow_ambiguous_restart)
        self.orchestrator_backoff = orchestrator_backoff
        self.sleep_fn = sleep_fn
        self._spec: ModelSpec = get_model_spec(plan.model_key)
        backend_spec = getattr(backend, "spec", None)
        if isinstance(backend_spec, ModelSpec) and (
            backend_spec.model_id != self._spec.model_id
            or backend_spec.revision != self._spec.revision
        ):
            raise BenchmarkRunnerError(
                "Backend model identity does not match the planned model specification"
            )
        self._model_identity = ModelIdentity(self._spec.model_id, self._spec.revision)
        generation_factory = getattr(backend, "generation_config", None)
        if callable(generation_factory):
            generation = generation_factory(
                max_new_tokens=plan.max_new_tokens, seed=plan.seed
            )
        else:
            generation = GenerationConfig(
                do_sample=False,
                seed=plan.seed,
                max_new_tokens=plan.max_new_tokens,
            )
        if not isinstance(generation, GenerationConfig):
            raise BenchmarkRunnerError(
                "backend.generation_config must return a GenerationConfig"
            )
        if (
            generation.do_sample is not False
            or generation.max_new_tokens != plan.max_new_tokens
            or generation.seed != plan.seed
            or generation.repetition_penalty != 1.0
        ):
            raise BenchmarkPlanError(
                "Backend effective generation configuration does not match the "
                "approved greedy plan settings"
            )
        self._generation = generation
        self._generation_sha256 = generation.configuration_sha256()
        context = context or build_synthetic_context(
            workload_tokens=plan.workload_tokens
        )
        if set(context.workloads) != set(plan.workload_tokens):
            raise BenchmarkPlanError(
                "Synthetic context workloads do not match the benchmark plan"
            )
        assert_synthetic_only(context)
        self.context = context
        self._scoring_configuration_sha256 = (
            context.configuration.configuration_sha256
        )
        self._runtime_payload = _runtime_payload(backend)
        self._runtime_configuration_sha256 = _runtime_identity_sha256(backend)
        root = Path(private_root).expanduser()
        if root.is_symlink():
            raise BenchmarkStateError("Private benchmark root must not be a symlink")
        self.private_root = root.resolve(strict=False)
        self.worker_root = (
            self.private_root
            / run_id
            / plan.model_key
            / plan.execution_mode
            / f"worker_{plan.worker_index}"
        )
        self.state = BenchmarkStateStore(self.worker_root)
        self._started_clock = time.perf_counter()
        self._started_utc = _utc_now()
        self._cells_executed = 0
        self._cells_skipped = 0
        self._ambiguous_restarts = 0
        self._manifest = self._build_manifest()
        self.state.write_manifest(self._manifest)
        self._manifest = self.state.load_manifest() or self._manifest
        self._expected_cells = self._expected_cells()
        existing_summary = self.state.load_summary() or {}
        load_peak = (
            self._runtime_payload.get("load_peak_memory")
            if isinstance(self._runtime_payload, Mapping)
            else None
        )
        self._peak_memory = merge_memory_peaks(
            existing_summary.get("memory_peak"), load_peak
        )
        self._environment = (
            _plain(environment)
            if environment is not None
            else capture_environment(include_gpu=True)
        )
        self._write_summary()
        _reset_backend_peak(backend)

    @property
    def model_spec(self) -> ModelSpec:
        return self._spec

    def _build_manifest(self) -> dict[str, Any]:
        return {
            "schema_version": WORKER_MANIFEST_SCHEMA_VERSION,
            "run_id": self.run_id,
            "model_key": self.plan.model_key,
            "execution_mode": self.plan.execution_mode,
            "worker_index": self.plan.worker_index,
            "worker_count": self.plan.worker_count,
            "plan": {
                "batch_sizes": list(self.plan.batch_sizes),
                "workload_tokens": list(self.plan.workload_tokens),
                "conditions": list(self.plan.conditions),
                "repeats": self.plan.repeats,
                "max_new_tokens": self.plan.max_new_tokens,
                "seed": self.plan.seed,
            },
            "assigned_units": [
                [target, condition, repeat]
                for target, condition, repeat in self.plan.assigned_units()
            ],
            "model_identity": self._model_identity.to_dict(),
            "model_spec": _plain(self._spec.to_public_dict()),
            "generation_config": _plain(self._generation.to_dict()),
            "generation_configuration_sha256": self._generation_sha256,
            "scoring_configuration_sha256": self._scoring_configuration_sha256,
            "runtime_configuration_sha256": self._runtime_configuration_sha256,
            "runtime_config": self._runtime_payload,
            "backend_id": self.backend.backend_id,
            "synthetic_provenance": _plain(self.context.public_provenance()),
            "synthetic_only": True,
            "held_out_execution_authorized": False,
            "quality_metrics_computed": False,
        }

    def _expected_cells(self) -> dict[str, tuple[int, tuple[tuple[int, str, int], ...]]]:
        expected: dict[str, tuple[int, tuple[tuple[int, str, int], ...]]] = {}
        for batch_size in sorted(self.plan.batch_sizes):
            for group in self.plan.batch_groups(batch_size):
                cell_id = cell_id_for(
                    batch_size=batch_size,
                    units=group,
                    model_key=self.plan.model_key,
                    generation_config_sha256=self._generation_sha256,
                    scoring_configuration_sha256=self._scoring_configuration_sha256,
                )
                expected[cell_id] = (batch_size, group)
        return expected

    def _scoring_request(self, unit: tuple[int, str, int]) -> ScoringRequest:
        target, condition, repeat = unit
        return self.context.request(
            target_tokens=target,
            condition=condition,
            repeat=repeat,
            model=self._model_identity,
            generation=self._generation,
        )

    def _build_backend_request(
        self, scoring_request: ScoringRequest
    ) -> BackendRequest:
        built = build_prompt(
            essay_text=scoring_request.essay_text,
            writing_prompt=scoring_request.writing_prompt,
            condition=scoring_request.condition,
            rubric_payload=scoring_request.rubric_payload,
        )
        return BackendRequest(
            messages=tuple(messages_from_dicts(built.messages)),
            model=scoring_request.model,
            generation=scoring_request.generation,
        )

    def _request_identity(self, scoring_request: ScoringRequest):
        backend_request = self._build_backend_request(scoring_request)
        return build_scoring_request_identity(
            dataset_version=scoring_request.dataset_version,
            essay_id=scoring_request.essay_id,
            essay_text=scoring_request.essay_text,
            model=scoring_request.model,
            condition=scoring_request.condition,
            repeat=scoring_request.repeat,
            configuration=scoring_request.configuration,
            generation=scoring_request.generation,
            prompt_messages=backend_request.messages,
        )

    def _expected_group_data(
        self, group: Sequence[tuple[int, str, int]]
    ) -> tuple[list[ScoringRequest], list[Any], list[BackendRequest], list[str]]:
        scoring_requests = [self._scoring_request(unit) for unit in group]
        identities = [self._request_identity(request) for request in scoring_requests]
        backend_requests = [
            self._build_backend_request(request) for request in scoring_requests
        ]
        keys = [backend_request_key(request) for request in backend_requests]
        if len(set(keys)) != len(keys):
            raise BenchmarkRunnerError(
                "Planned batch contains duplicate backend request identities"
            )
        return scoring_requests, identities, backend_requests, keys

    def _write_summary(self) -> dict[str, Any]:
        elapsed = time.perf_counter() - self._started_clock
        summary = {
            "schema_version": WORKER_SUMMARY_SCHEMA_VERSION,
            "run_id": self.run_id,
            "model_key": self.plan.model_key,
            "execution_mode": self.plan.execution_mode,
            "worker_index": self.plan.worker_index,
            "worker_count": self.plan.worker_count,
            "backend_id": self.backend.backend_id,
            "runtime_configuration_sha256": self._runtime_configuration_sha256,
            "runtime_config": self._runtime_payload,
            "environment": self._environment,
            "memory_peak": self._peak_memory,
            "completed_cell_count": len(self.state.list_completed_cell_ids()),
            "expected_cell_count": len(self._expected_cells),
            "invocation": {
                "started_at_utc": self._started_utc,
                "updated_at_utc": _utc_now(),
                "cells_executed_this_invocation": self._cells_executed,
                "cells_skipped_completed_this_invocation": self._cells_skipped,
                "ambiguous_restarts_this_invocation": self._ambiguous_restarts,
                "wall_seconds_this_invocation": elapsed,
            },
            "privacy": {
                "synthetic_only": True,
                "student_essays_processed": False,
                "held_out_execution_authorized": False,
                "raw_responses_private_only": True,
            },
        }
        self.state.write_summary(summary)
        return summary

    def _update_memory_peak(self) -> None:
        snapshot = _backend_memory_snapshot(self.backend)
        if snapshot:
            self._peak_memory = merge_memory_peaks(self._peak_memory, snapshot)

    def _invoke_batch(
        self, backend_requests: Sequence[BackendRequest]
    ) -> list[BackendResponse]:
        generate_batch = getattr(self.backend, "generate_batch", None)
        if callable(generate_batch):
            responses = generate_batch(list(backend_requests))
        else:
            responses = [self.backend.generate(request) for request in backend_requests]
        if not isinstance(responses, (list, tuple)):
            raise TypeError("batch backend must return a sequence of BackendResponse")
        if len(responses) != len(backend_requests):
            raise ValueError(
                "batch backend response count does not match request count"
            )
        if any(not isinstance(response, BackendResponse) for response in responses):
            raise TypeError("batch backend must return BackendResponse objects")
        return list(responses)

    def _validate_cell_result(
        self,
        result: Mapping[str, Any],
        *,
        cell_id: str,
        batch_size: int,
        expected_request_ids: Sequence[str],
    ) -> None:
        if result.get("schema_version") != CELL_RESULT_SCHEMA_VERSION:
            raise BenchmarkStateCorruptionError("Unexpected cell result schema version")
        if result.get("cell_id") != cell_id:
            raise BenchmarkStateCorruptionError("Cell result ID mismatch")
        if int(result.get("batch_size", -1)) != batch_size:
            raise BenchmarkStateCorruptionError("Cell result batch size mismatch")
        if list(result.get("request_ids") or []) != list(expected_request_ids):
            raise BenchmarkStateCorruptionError(
                "Cell result request identity list does not match planned batch"
            )
        if result.get("generation_configuration_sha256") != self._generation_sha256:
            raise BenchmarkStateCorruptionError(
                "Cell result generation configuration hash mismatch"
            )
        if (
            result.get("scoring_configuration_sha256")
            != self._scoring_configuration_sha256
        ):
            raise BenchmarkStateCorruptionError(
                "Cell result scoring configuration hash mismatch"
            )

    def _decode_staged(
        self,
        staged: Mapping[str, Any],
        *,
        cell_id: str,
        batch_size: int,
        expected_keys: Sequence[str],
    ) -> tuple[float, dict[str, BackendResponse]]:
        if staged.get("schema_version") != STAGED_RESPONSES_SCHEMA_VERSION:
            raise BenchmarkStateCorruptionError("Unexpected staged responses schema")
        if staged.get("cell_id") != cell_id:
            raise BenchmarkStateCorruptionError("Staged responses cell ID mismatch")
        if int(staged.get("batch_size", -1)) != batch_size:
            raise BenchmarkStateCorruptionError("Staged responses batch size mismatch")
        if list(staged.get("request_keys") or []) != list(expected_keys):
            raise BenchmarkStateCorruptionError(
                "Staged response keys do not match planned backend request order"
            )
        try:
            batch_seconds = float(staged["batch_seconds"])
        except (KeyError, TypeError, ValueError) as exc:
            raise BenchmarkStateCorruptionError(
                "Staged batch latency is invalid"
            ) from exc
        if batch_seconds < 0:
            raise BenchmarkStateCorruptionError("Staged batch latency is negative")
        response_entries = staged.get("responses")
        if not isinstance(response_entries, list) or len(response_entries) != len(
            expected_keys
        ):
            raise BenchmarkStateCorruptionError(
                "Staged responses count does not match planned batch"
            )
        response_map: dict[str, BackendResponse] = {}
        for index, (entry, expected_key) in enumerate(
            zip(response_entries, expected_keys)
        ):
            if not isinstance(entry, Mapping):
                raise BenchmarkStateCorruptionError("Staged response entry is invalid")
            if entry.get("request_key") != expected_key:
                raise BenchmarkStateCorruptionError(
                    "Staged response request key does not match planned order"
                )
            try:
                response = BackendResponse.from_private_dict(
                    entry["backend_response"]
                )
            except Exception as exc:
                raise BenchmarkStateCorruptionError(
                    "Staged backend response failed deserialization"
                ) from exc
            response_map[expected_key] = response
        if len(response_map) != len(expected_keys):
            raise BenchmarkStateCorruptionError(
                "Staged responses contain duplicate request keys"
            )
        return batch_seconds, response_map

    def _request_record(
        self,
        *,
        scoring_request: ScoringRequest,
        identity: Any,
        execution: Any,
        backend_key: str,
        initial_response: BackendResponse,
        replay_backend: ReplayBackend,
        batch_size: int,
        batch_count: int,
        batch_seconds: float,
        execute_elapsed_seconds: float,
    ) -> dict[str, Any]:
        attempts = execution.attempts
        attempt_status_counts: dict[str, int] = {}
        backend_failure_codes: dict[str, int] = {}
        scoring_failure_codes: dict[str, int] = {}
        truncated_attempt_count = 0
        total_input_tokens = 0
        total_output_tokens = 0
        for attempt in attempts:
            response = attempt.backend_response
            attempt_status_counts[response.status.value] = (
                attempt_status_counts.get(response.status.value, 0) + 1
            )
            if response.failure is not None:
                backend_failure_codes[response.failure.code] = (
                    backend_failure_codes.get(response.failure.code, 0) + 1
                )
            if response.status is ExecutionStatus.TRUNCATION:
                truncated_attempt_count += 1
            if response.input_tokens is not None:
                total_input_tokens += int(response.input_tokens)
            if response.output_tokens is not None:
                total_output_tokens += int(response.output_tokens)
            if attempt.scoring_result is not None:
                for failure in attempt.scoring_result.all_failures:
                    scoring_failure_codes[failure.code.value] = (
                        scoring_failure_codes.get(failure.code.value, 0) + 1
                    )
        result = execution.selected_result
        extra_seconds = float(
            replay_backend.extra_seconds_by_key.get(backend_key, 0.0)
        )
        extra_calls = int(
            replay_backend.extra_call_count_by_key.get(backend_key, 0)
        )
        batch_attributed = (
            float(batch_seconds) / float(batch_count) if batch_count > 0 else 0.0
        )
        validation_persistence_seconds = max(
            0.0, float(execute_elapsed_seconds) - extra_seconds
        )
        generation_seconds = batch_attributed + extra_seconds
        e2e_seconds = generation_seconds + validation_persistence_seconds
        condition = scoring_request.condition
        repeat = scoring_request.repeat
        # Derive target from the workload fixture by exact essay text match, not
        # from any private/student identifier.
        workload_target = next(
            target_tokens
            for target_tokens, workload in self.context.workloads.items()
            if workload.essay_text == scoring_request.essay_text
        )
        all_scores_available = bool(result and result.all_scores_available)
        schema_compliant = bool(
            result and result.top_level_valid and result.all_format_valid
        )
        exact_quote_authentic = bool(result and result.all_evidence_valid)
        full_response_compliant = bool(
            result
            and result.all_scores_available
            and result.all_format_valid
            and result.all_auxiliary_fields_valid
            and result.all_evidence_valid
        )
        score_available_count = (
            sum(
                1
                for criterion in result.criteria.values()
                if criterion.score_available
            )
            if result is not None
            else 0
        )
        return {
            "schema_version": "aes.benchmark_request_record.v1",
            "request_id": identity.request_id,
            "batch_size": int(batch_size),
            "workload_target_tokens": int(workload_target),
            "condition": condition,
            "repeat": int(repeat),
            "status": execution.status,
            "completed": bool(execution.completed),
            "terminal_failure": not bool(execution.completed),
            "selected_attempt_number": execution.selected_attempt_number,
            "backend_call_count": int(execution.backend_call_count),
            "transport_retry_count": int(execution.transport_retry_count),
            "regeneration_count": int(execution.regeneration_count),
            "extra_backend_call_count": extra_calls,
            "attempt_status_counts": dict(sorted(attempt_status_counts.items())),
            "backend_failure_code_counts": dict(sorted(backend_failure_codes.items())),
            "scoring_failure_code_counts": dict(sorted(scoring_failure_codes.items())),
            "truncated_attempt_count": int(truncated_attempt_count),
            "all_scores_available": all_scores_available,
            "schema_compliant": schema_compliant,
            "exact_quote_authentic": exact_quote_authentic,
            "full_response_compliant": full_response_compliant,
            "score_available_count": int(score_available_count),
            "initial_backend_status": initial_response.status.value,
            "initial_finish_reason": initial_response.finish_reason,
            "initial_failure_code": (
                initial_response.failure.code
                if initial_response.failure is not None
                else None
            ),
            "initial_input_tokens": initial_response.input_tokens,
            "initial_output_tokens": initial_response.output_tokens,
            "total_input_tokens": int(total_input_tokens),
            "total_output_tokens": int(total_output_tokens),
            "batch_generation_seconds_attributed": batch_attributed,
            "extra_generation_seconds": extra_seconds,
            "validation_persistence_seconds": validation_persistence_seconds,
            "generation_seconds": generation_seconds,
            "e2e_seconds": e2e_seconds,
        }

    def run(self) -> BenchmarkRunOutcome:
        """Execute/resume all planned cells for this worker."""
        for batch_size in sorted(self.plan.batch_sizes):
            store = ScoringResultStore(
                self.worker_root / f"batch_{batch_size}" / "scoring",
                private_root=True,
            )
            for group in self.plan.batch_groups(batch_size):
                cell_id = cell_id_for(
                    batch_size=batch_size,
                    units=group,
                    model_key=self.plan.model_key,
                    generation_config_sha256=self._generation_sha256,
                    scoring_configuration_sha256=self._scoring_configuration_sha256,
                )
                scoring_requests, identities, backend_requests, expected_keys = (
                    self._expected_group_data(group)
                )
                expected_request_ids = [identity.request_id for identity in identities]
                existing_result = self.state.load_cell_result(cell_id)
                if existing_result is not None:
                    self._validate_cell_result(
                        existing_result,
                        cell_id=cell_id,
                        batch_size=batch_size,
                        expected_request_ids=expected_request_ids,
                    )
                    if self.state.load_cell_responses(cell_id) is not None:
                        self.state.clear_cell_responses(cell_id)
                    if self.state.load_cell_inflight(cell_id) is not None:
                        self.state.clear_cell_inflight(cell_id)
                    self.state.clear_cell_request_records(cell_id)
                    self._cells_skipped += 1
                    continue

                staged = self.state.load_cell_responses(cell_id)
                if staged is not None:
                    # A staged response set confirms the batch backend call
                    # returned before the crash; never repeat it.
                    if self.state.load_cell_inflight(cell_id) is not None:
                        self.state.clear_cell_inflight(cell_id)
                    batch_seconds, response_map = self._decode_staged(
                        staged,
                        cell_id=cell_id,
                        batch_size=batch_size,
                        expected_keys=expected_keys,
                    )
                else:
                    inflight = self.state.load_cell_inflight(cell_id)
                    if inflight is not None:
                        if not self.allow_ambiguous_restart:
                            raise BenchmarkAmbiguousRecoveryError(
                                "Benchmark batch call has unknown completion status "
                                f"for cell {cell_id[:12]}; rerun with explicit "
                                "--allow-ambiguous-restart to archive the marker "
                                "and execute again within a new call"
                            )
                        self.state.archive_cell_inflight(cell_id, inflight)
                        self.state.clear_cell_inflight(cell_id)
                        self._ambiguous_restarts += 1
                    self.state.write_cell_inflight(
                        cell_id,
                        {
                            "cell_id": cell_id,
                            "batch_size": batch_size,
                            "batch_request_count": len(group),
                            "backend_request_keys": expected_keys,
                            "backend_id": self.backend.backend_id,
                            "request_identity_hashes": expected_request_ids,
                        },
                    )
                    started = time.perf_counter()
                    try:
                        responses = self._invoke_batch(backend_requests)
                    except Exception as exc:
                        raise BenchmarkBackendInvocationError(
                            "batch_backend_exception",
                            "Backend batch generation failed; inflight marker retained",
                            exception_type=type(exc).__name__,
                        ) from exc
                    batch_seconds = time.perf_counter() - started
                    if len(responses) != len(expected_keys):
                        raise BenchmarkBackendInvocationError(
                            "batch_response_count_mismatch",
                            "Backend batch response count did not match requests",
                        )
                    staged_payload = {
                        "schema_version": STAGED_RESPONSES_SCHEMA_VERSION,
                        "cell_id": cell_id,
                        "batch_size": batch_size,
                        "batch_seconds": batch_seconds,
                        "backend_id": self.backend.backend_id,
                        "request_keys": expected_keys,
                        "responses": [
                            {
                                "request_key": key,
                                "backend_response": response.to_private_dict(),
                            }
                            for key, response in zip(expected_keys, responses)
                        ],
                    }
                    self.state.write_cell_responses(cell_id, staged_payload)
                    self.state.clear_cell_inflight(cell_id)
                    batch_seconds, response_map = self._decode_staged(
                        staged_payload,
                        cell_id=cell_id,
                        batch_size=batch_size,
                        expected_keys=expected_keys,
                    )

                replay_backend = ReplayBackend(
                    response_map, fallback_backend=self.backend
                )
                orchestrator = ScoringOrchestrator(
                    replay_backend,
                    store,
                    backoff=self.orchestrator_backoff,
                    sleep_fn=self.sleep_fn,
                )
                request_records: list[dict[str, Any]] = []
                for scoring_request, identity, backend_key in zip(
                    scoring_requests, identities, expected_keys
                ):
                    existing_record = self.state.load_cell_request_record(
                        cell_id, identity.request_id
                    )
                    if existing_record is not None:
                        if existing_record.get("request_id") != identity.request_id:
                            raise BenchmarkStateCorruptionError(
                                "Per-request benchmark record identity mismatch"
                            )
                        request_records.append(existing_record)
                        continue
                    execute_started = time.perf_counter()
                    execution = orchestrator.execute(
                        scoring_request,
                        allow_ambiguous_restart=self.allow_ambiguous_restart,
                    )
                    execute_elapsed = time.perf_counter() - execute_started
                    if execution.request_id != identity.request_id:
                        raise BenchmarkStateCorruptionError(
                            "Orchestrator request identity changed during benchmark replay"
                        )
                    record = self._request_record(
                        scoring_request=scoring_request,
                        identity=identity,
                        execution=execution,
                        backend_key=backend_key,
                        initial_response=response_map[backend_key],
                        replay_backend=replay_backend,
                        batch_size=batch_size,
                        batch_count=len(group),
                        batch_seconds=batch_seconds,
                        execute_elapsed_seconds=execute_elapsed,
                    )
                    self.state.write_cell_request_record(
                        cell_id, identity.request_id, record
                    )
                    request_records.append(record)
                cell_payload = {
                    "schema_version": CELL_RESULT_SCHEMA_VERSION,
                    "cell_id": cell_id,
                    "batch_size": int(batch_size),
                    "batch_request_count": len(group),
                    "batch_generation_seconds": float(batch_seconds),
                    "backend_id": self.backend.backend_id,
                    "model_key": self.plan.model_key,
                    "model_identity": self._model_identity.to_dict(),
                    "generation_configuration_sha256": self._generation_sha256,
                    "scoring_configuration_sha256": self._scoring_configuration_sha256,
                    "request_ids": expected_request_ids,
                    "requests": request_records,
                }
                self.state.write_cell_result(cell_id, cell_payload)
                self.state.clear_cell_responses(cell_id)
                self.state.clear_cell_inflight(cell_id)
                self.state.clear_cell_request_records(cell_id)
                self._cells_executed += 1
                self._update_memory_peak()
                self._write_summary()
        self._update_memory_peak()
        summary = self._write_summary()
        return BenchmarkRunOutcome(
            worker_root=self.worker_root,
            run_id=self.run_id,
            model_key=self.plan.model_key,
            execution_mode=self.plan.execution_mode,
            worker_index=self.plan.worker_index,
            worker_count=self.plan.worker_count,
            expected_cell_count=len(self._expected_cells),
            cells_executed_this_invocation=self._cells_executed,
            cells_skipped_completed_this_invocation=self._cells_skipped,
            ambiguous_restarts_this_invocation=self._ambiguous_restarts,
            cells_completed_total=len(self.state.list_completed_cell_ids()),
            summary=summary,
        )
