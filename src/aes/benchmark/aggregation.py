"""Consolidate private benchmark workers into privacy-safe feasibility reports.

The consolidation process never treats private per-request files as public
data. It cross-checks every worker manifest, deterministic cell identity,
per-request staging/checkpoint record and T03 scoring checkpoint, refuses
missing or duplicate coverage, merges measured synthetic metrics, computes
clearly labelled projections, and exports only aggregate/public records.
"""

from __future__ import annotations

import csv
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from aes.backends.base import BackendRequest, GenerationConfig, ModelIdentity, messages_from_dicts
from aes.backends.hf_models import MODEL_ORDER, MODEL_SPECS, get_model_spec
from aes.benchmark.metrics import (
    ESSAY_PROJECTION_COUNTS,
    aggregate_request_records,
    memory_peak_summary,
    merge_memory_peaks,
    normalize_memory_snapshot,
    project_runtime,
)
from aes.benchmark.plan import (
    BenchmarkPlan,
    BenchmarkPlanError,
    assert_held_out_execution_disabled,
    assert_no_quality_metrics_in_report,
    assert_synthetic_only,
    cell_id_for,
    verify_partition_completeness,
)
from aes.benchmark.synthetic import (
    SYNTHETIC_DATASET_VERSION,
    SyntheticBenchmarkContext,
    build_synthetic_context,
)
from aes.benchmark.state import (
    BenchmarkAmbiguousRecoveryError,
    BenchmarkStateCorruptionError,
    BenchmarkStateError,
    BenchmarkStateStore,
    validate_safe_component,
)
from aes.canonical_json import canonical_json_sha256
from aes.data.privacy import (
    PrivacyViolationError,
    assert_public_payload_safe,
    write_public_json,
    write_public_text,
)
from aes.prompts.builder import build_prompt
from aes.scoring import (
    ScoringResultStore,
    build_scoring_request_identity,
)

FEASIBILITY_REPORT_SCHEMA_VERSION = "aes.t04_feasibility_report.v1"
CONSOLIDATED_AGGREGATE_SCHEMA_VERSION = "aes.benchmark_aggregate.v1"
PENDING_REPORT_SCHEMA_VERSION = "aes.t04_feasibility_report.v1"

FEASIBILITY_COLUMNS: tuple[str, ...] = (
    "Model",
    "GPU configuration",
    "Peak VRAM",
    "Throughput",
    "Median latency",
    "P90 latency",
    "Score availability",
    "Schema compliance",
    "Projected runtime",
)

PROJECTION_COLUMNS: tuple[str, ...] = (
    "Model",
    "GPU configuration",
    "Batch size",
    "Essay count",
    "Basis",
    "Base requests",
    "Repeated-run requests",
    "Total requests",
    "Expected extra retry/regeneration calls",
    "Loading seconds",
    "Generation seconds",
    "Retry/regeneration seconds",
    "Checkpoint validation/persistence seconds",
    "Total seconds",
    "Total minutes",
    "Total hours",
)


class BenchmarkConsolidationError(RuntimeError):
    """Sanitized failure while verifying/aggregating benchmark worker stores."""


def _require_mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise BenchmarkConsolidationError(f"{label} must be a JSON object")
    return value


def _require_str(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise BenchmarkConsolidationError(f"{label} must be a nonempty string")
    return value


def _validate_public_output_path(path: Path) -> Path:
    """Refuse writing public reports inside private/raw directories."""
    normalized = Path(path).expanduser()
    if any(part.casefold() in {"private", "raw"} for part in normalized.parts):
        raise PrivacyViolationError(
            "Public benchmark output must not be placed under private/raw paths"
        )
    return normalized


def _worker_directory(base: Path, index: int) -> Path:
    return base / f"worker_{index}"


def _discover_worker_directories(
    mode_dir: Path, *, expected_worker_count: int | None
) -> list[Path]:
    if not mode_dir.is_dir():
        raise BenchmarkConsolidationError(
            f"Benchmark execution directory is missing for {mode_dir.name}"
        )
    if mode_dir.is_symlink():
        raise BenchmarkConsolidationError(
            "Benchmark execution directory must not be a symbolic link"
        )
    workers: dict[int, Path] = {}
    for path in sorted(mode_dir.iterdir()):
        if path.name.startswith("."):
            continue
        if not path.is_dir() or not path.name.startswith("worker_"):
            raise BenchmarkConsolidationError(
                "Unexpected entry in benchmark execution directory; expected only worker_<index> directories"
            )
        if path.is_symlink():
            raise BenchmarkConsolidationError(
                "Benchmark worker directory must not be a symbolic link"
            )
        suffix = path.name[len("worker_") :]
        if not suffix.isdigit() or (len(suffix) > 1 and suffix.startswith("0")):
            raise BenchmarkConsolidationError("Malformed benchmark worker directory name")
        index = int(suffix)
        if index in workers:
            raise BenchmarkConsolidationError("Duplicate benchmark worker index")
        workers[index] = path
    if not workers:
        raise BenchmarkConsolidationError("No benchmark worker directories were found")
    expected_indices = set(range(len(workers)))
    if set(workers) != expected_indices:
        raise BenchmarkConsolidationError(
            "Benchmark worker directories must be contiguous worker_0..worker_N-1"
        )
    if expected_worker_count is not None:
        if isinstance(expected_worker_count, bool) or expected_worker_count < 1:
            raise BenchmarkConsolidationError(
                "expected_worker_count must be a positive integer"
            )
        if len(workers) != expected_worker_count:
            raise BenchmarkConsolidationError(
                "Observed benchmark worker count does not match the expected worker count"
            )
    return [workers[index] for index in range(len(workers))]


def _reconstruct_plan(manifest: Mapping[str, Any]) -> BenchmarkPlan:
    plan_meta = _require_mapping(manifest.get("plan"), "worker manifest plan")
    for label in ("batch_sizes", "workload_tokens", "conditions"):
        if not isinstance(plan_meta.get(label), list):
            raise BenchmarkConsolidationError(
                f"worker manifest plan.{label} must be a list"
            )
    try:
        return BenchmarkPlan(
            model_key=_require_str(manifest.get("model_key"), "manifest model_key"),
            execution_mode=_require_str(
                manifest.get("execution_mode"), "manifest execution_mode"
            ),
            batch_sizes=tuple(plan_meta["batch_sizes"]),
            workload_tokens=tuple(plan_meta["workload_tokens"]),
            conditions=tuple(plan_meta["conditions"]),
            repeats=plan_meta.get("repeats"),
            max_new_tokens=plan_meta.get("max_new_tokens"),
            seed=plan_meta.get("seed"),
            worker_index=manifest.get("worker_index"),
            worker_count=manifest.get("worker_count"),
        )
    except (BenchmarkPlanError, KeyError, TypeError, ValueError) as exc:
        raise BenchmarkConsolidationError(
            f"Invalid benchmark plan in worker manifest: {exc}"
        ) from exc


def _reconstruct_generation_config(manifest: Mapping[str, Any]) -> GenerationConfig:
    stored = _require_mapping(
        manifest.get("generation_config"), "manifest generation_config"
    )
    fields = {
        key: stored.get(key)
        for key in (
            "do_sample",
            "seed",
            "max_new_tokens",
            "repetition_penalty",
            "temperature",
            "top_p",
        )
    }
    if "extra" in stored:
        fields["extra"] = stored["extra"]
    try:
        config = GenerationConfig(**fields)
    except (TypeError, ValueError) as exc:
        raise BenchmarkConsolidationError(
            f"Invalid stored generation configuration: {exc}"
        ) from exc
    if config.configuration_sha256() != manifest.get(
        "generation_configuration_sha256"
    ):
        raise BenchmarkConsolidationError(
            "Stored generation configuration does not match its recorded SHA-256"
        )
    if (
        config.do_sample is not False
        or config.repetition_penalty != 1.0
        or config.seed != 42
        or config.max_new_tokens != 1024
    ):
        raise BenchmarkConsolidationError(
            "Stored generation configuration deviates from the approved greedy seed-42 1024-token policy"
        )
    return config


def _validate_runtime_config(
    manifest: Mapping[str, Any],
    generation: GenerationConfig,
    spec: Any,
) -> dict[str, Any]:
    runtime = _require_mapping(
        manifest.get("runtime_config"), "worker runtime configuration"
    )
    required = (
        "model_id",
        "model_revision",
        "tokenizer_revision",
        "chat_template_sha256",
        "chat_template_style",
        "enable_thinking",
        "quantization",
        "compute_dtype",
        "attn_implementation",
        "generation_extra",
        "configuration_sha256",
        "device_map",
        "gpu_names",
        "load_seconds",
        "dependency_versions",
    )
    missing = [key for key in required if key not in runtime]
    if missing:
        raise BenchmarkConsolidationError(
            "Worker runtime configuration is missing required effective settings: "
            + ", ".join(missing)
        )
    if runtime["model_id"] != spec.model_id or runtime["model_revision"] != spec.revision:
        raise BenchmarkConsolidationError(
            "Worker runtime checkpoint identity does not match the verified model registry"
        )
    if runtime["tokenizer_revision"] != spec.tokenizer_revision:
        raise BenchmarkConsolidationError(
            "Worker tokenizer revision does not match the verified registry"
        )
    if runtime["quantization"] != spec.quantization or runtime["compute_dtype"] != spec.compute_dtype:
        raise BenchmarkConsolidationError(
            "Worker quantization/compute precision does not match the registered model profile"
        )
    if runtime["attn_implementation"] != spec.attn_implementation:
        raise BenchmarkConsolidationError(
            "Worker attention implementation does not match the registered model profile"
        )
    if runtime["chat_template_style"] != spec.chat_template_style:
        raise BenchmarkConsolidationError(
            "Worker chat template style does not match the registered model profile"
        )
    if runtime["enable_thinking"] != spec.enable_thinking:
        raise BenchmarkConsolidationError(
            "Worker thinking-mode policy does not match the registered model profile"
        )
    if not isinstance(runtime["chat_template_sha256"], str) or len(
        runtime["chat_template_sha256"]
    ) != 64:
        raise BenchmarkConsolidationError("Invalid chat-template SHA-256 in runtime config")
    generation_extra = _require_mapping(
        runtime["generation_extra"], "runtime generation_extra"
    )
    if dict(generation_extra) != dict(generation.extra):
        raise BenchmarkConsolidationError(
            "Runtime generation_extra differs from the request-level generation extra"
        )
    expected_generation_extra = {
        "enable_thinking": spec.enable_thinking,
        "chat_template_sha256": runtime["chat_template_sha256"],
        "chat_template_style": spec.chat_template_style,
        "quantization": spec.quantization,
        "compute_dtype": spec.compute_dtype,
        "attn_implementation": spec.attn_implementation,
    }
    if dict(generation_extra) != expected_generation_extra:
        raise BenchmarkConsolidationError(
            "Runtime generation_extra does not bind all effective model-level "
            "chat-template, thinking, quantization and precision settings"
        )
    identity_payload = {
        "model_id": runtime["model_id"],
        "model_revision": runtime["model_revision"],
        "tokenizer_revision": runtime["tokenizer_revision"],
        "chat_template_sha256": runtime["chat_template_sha256"],
        "chat_template_style": runtime["chat_template_style"],
        "enable_thinking": runtime["enable_thinking"],
        "quantization": runtime["quantization"],
        "compute_dtype": runtime["compute_dtype"],
        "attn_implementation": runtime["attn_implementation"],
        "generation_extra": dict(generation_extra),
    }
    expected_sha = canonical_json_sha256(identity_payload)
    if runtime["configuration_sha256"] != expected_sha:
        raise BenchmarkConsolidationError(
            "Worker runtime configuration SHA-256 does not verify"
        )
    if manifest.get("runtime_configuration_sha256") != expected_sha:
        raise BenchmarkConsolidationError(
            "Worker manifest runtime identity hash differs from runtime configuration"
        )
    load_seconds = runtime["load_seconds"]
    if (
        isinstance(load_seconds, bool)
        or not isinstance(load_seconds, (int, float))
        or not math.isfinite(float(load_seconds))
        or float(load_seconds) < 0
    ):
        raise BenchmarkConsolidationError("Worker load_seconds must be finite and nonnegative")
    if not isinstance(runtime["device_map"], Mapping):
        raise BenchmarkConsolidationError("Worker device_map must be an object")
    if not isinstance(runtime["gpu_names"], list) or any(
        not isinstance(name, str) or not name for name in runtime["gpu_names"]
    ):
        raise BenchmarkConsolidationError("Worker gpu_names must be a list of strings")
    if not isinstance(runtime["dependency_versions"], Mapping):
        raise BenchmarkConsolidationError("Worker dependency_versions must be an object")
    return dict(runtime)


def _expected_cells_for_worker(
    plan: BenchmarkPlan,
    *,
    generation_configuration_sha256: str,
    scoring_configuration_sha256: str,
) -> dict[str, tuple[int, tuple[tuple[int, str, int], ...]]]:
    expected: dict[str, tuple[int, tuple[tuple[int, str, int], ...]]] = {}
    for batch_size in plan.batch_sizes:
        for group in plan.batch_groups(batch_size):
            cell_id = cell_id_for(
                batch_size=batch_size,
                units=group,
                model_key=plan.model_key,
                generation_config_sha256=generation_configuration_sha256,
                scoring_configuration_sha256=scoring_configuration_sha256,
            )
            if cell_id in expected:
                raise BenchmarkConsolidationError(
                    "Deterministic cell identity collision in benchmark plan"
                )
            expected[cell_id] = (batch_size, group)
    return expected


def _expected_request_data(
    context: SyntheticBenchmarkContext,
    unit: tuple[int, str, int],
    *,
    model: ModelIdentity,
    generation: GenerationConfig,
):
    target, condition, repeat = unit
    request = context.request(
        target_tokens=target,
        condition=condition,
        repeat=repeat,
        model=model,
        generation=generation,
    )
    built = build_prompt(
        essay_text=request.essay_text,
        writing_prompt=request.writing_prompt,
        condition=request.condition,
        rubric_payload=request.rubric_payload,
    )
    messages = tuple(messages_from_dicts(built.messages))
    backend_request = BackendRequest(
        messages=messages, model=model, generation=generation
    )
    identity = build_scoring_request_identity(
        dataset_version=request.dataset_version,
        essay_id=request.essay_id,
        essay_text=request.essay_text,
        model=model,
        condition=condition,
        repeat=repeat,
        configuration=context.configuration,
        generation=generation,
        prompt_messages=messages,
    )
    return request, identity, backend_request


def _check_no_unfinished_worker_state(
    state: BenchmarkStateStore,
    expected_cells: Mapping[str, Any],
) -> None:
    cells_dir = state.root / "cells"
    if not cells_dir.exists():
        raise BenchmarkConsolidationError(
            "Worker benchmark store has no cells directory"
        )
    if cells_dir.is_symlink() or not cells_dir.is_dir():
        raise BenchmarkConsolidationError("Worker cells path is invalid")
    for path in sorted(cells_dir.iterdir()):
        if not path.is_dir() or len(path.name) != 64:
            raise BenchmarkConsolidationError("Malformed benchmark cell directory")
        cell_id = path.name
        if cell_id not in expected_cells:
            raise BenchmarkConsolidationError(
                "Worker store contains a cell not present in its deterministic plan"
            )
        if not (path / "result.json").is_file():
            raise BenchmarkConsolidationError(
                "Worker store contains an incomplete benchmark cell; resume the worker before consolidation"
            )
        if (path / "inflight.json").exists() or (path / "responses.json").exists():
            raise BenchmarkConsolidationError(
                "Completed worker cell still has an active inflight/staged response marker"
            )
        requests_dir = path / "requests"
        if requests_dir.exists() and any(requests_dir.iterdir()):
            raise BenchmarkConsolidationError(
                "Completed worker cell still has pending per-request progress records"
            )
    summary = state.load_summary()
    if summary is None:
        raise BenchmarkConsolidationError("Worker summary document is missing")
    if int(summary.get("expected_cell_count", -1)) != len(expected_cells):
        raise BenchmarkConsolidationError(
            "Worker summary expected_cell_count does not match deterministic plan"
        )
    if int(summary.get("completed_cell_count", -1)) != len(expected_cells):
        raise BenchmarkConsolidationError(
            "Worker summary completed_cell_count does not match completed cells"
        )
    if summary.get("worker_index") != state.load_manifest().get("worker_index"):  # type: ignore[union-attr]
        raise BenchmarkConsolidationError("Worker summary index does not match manifest")


def _validate_cell_result(
    *,
    state: BenchmarkStateStore,
    store: ScoringResultStore,
    cell_id: str,
    batch_size: int,
    units: tuple[tuple[int, str, int], ...],
    result: Mapping[str, Any],
    context: SyntheticBenchmarkContext,
    manifest: Mapping[str, Any],
    model: ModelIdentity,
    generation: GenerationConfig,
    generation_sha256: str,
    scoring_sha256: str,
    model_key: str,
) -> list[dict[str, Any]]:
    if result.get("schema_version") != "aes.benchmark_cell.v1":
        raise BenchmarkConsolidationError("Unexpected benchmark cell schema version")
    if result.get("cell_id") != cell_id:
        raise BenchmarkConsolidationError("Benchmark cell ID does not match its directory")
    if result.get("batch_size") != batch_size:
        raise BenchmarkConsolidationError("Benchmark cell batch size mismatch")
    if result.get("batch_request_count") != len(units):
        raise BenchmarkConsolidationError("Benchmark cell request count mismatch")
    if result.get("model_key") != model_key:
        raise BenchmarkConsolidationError("Benchmark cell model key mismatch")
    if result.get("model_identity") != model.to_dict():
        raise BenchmarkConsolidationError("Benchmark cell model identity mismatch")
    if result.get("generation_configuration_sha256") != generation_sha256:
        raise BenchmarkConsolidationError(
            "Benchmark cell generation configuration hash mismatch"
        )
    if result.get("scoring_configuration_sha256") != scoring_sha256:
        raise BenchmarkConsolidationError(
            "Benchmark cell scoring configuration hash mismatch"
        )
    if not isinstance(result.get("request_ids"), list):
        raise BenchmarkConsolidationError("Benchmark cell request_ids must be a list")
    requests_in_cell = result.get("requests")
    if not isinstance(requests_in_cell, list) or len(requests_in_cell) != len(units):
        raise BenchmarkConsolidationError(
            "Benchmark cell per-request records count does not match planned batch"
        )
    expected_identities = []
    for unit in units:
        request, identity, _backend_request = _expected_request_data(
            context, unit, model=model, generation=generation
        )
        expected_identities.append((unit, request, identity))

    expected_request_ids = [identity.request_id for _, _, identity in expected_identities]
    if result.get("request_ids") != expected_request_ids:
        raise BenchmarkConsolidationError(
            "Benchmark cell request identities do not match the deterministic plan"
        )
    if len(set(expected_request_ids)) != len(expected_request_ids):
        raise BenchmarkConsolidationError("Duplicate request identities within benchmark cell")

    validated_records: list[dict[str, Any]] = []
    for record, (unit, _request, identity) in zip(
        requests_in_cell, expected_identities
    ):
        if not isinstance(record, Mapping):
            raise BenchmarkConsolidationError("Benchmark request record must be an object")
        if record.get("schema_version") != "aes.benchmark_request_record.v1":
            raise BenchmarkConsolidationError("Unexpected benchmark request record schema")
        if record.get("request_id") != identity.request_id:
            raise BenchmarkConsolidationError(
                "Benchmark request record identity mismatch"
            )
        if record.get("batch_size") != batch_size:
            raise BenchmarkConsolidationError("Benchmark request record batch size mismatch")
        target, condition, repeat = unit
        if (
            record.get("workload_target_tokens") != target
            or record.get("condition") != condition
            or record.get("repeat") != repeat
        ):
            raise BenchmarkConsolidationError(
                "Benchmark request record does not match its synthetic work unit"
            )
        if not store.request_exists(identity.request_id):
            raise BenchmarkConsolidationError(
                "Planned benchmark request is missing its T03 scoring checkpoint directory"
            )
        stored_request = store.load_request(identity.request_id)
        if stored_request is None:
            raise BenchmarkConsolidationError(
                "Benchmark request is missing its stored request manifest"
            )
        stored_identity = stored_request.get("identity")
        if not isinstance(stored_identity, Mapping) or stored_identity.get("request_id") != identity.request_id:
            raise BenchmarkConsolidationError("Stored scoring request identity mismatch")
        if stored_request.get("configuration_sha256") != scoring_sha256:
            raise BenchmarkConsolidationError("Stored scoring configuration hash mismatch")
        if stored_request.get("generation_config_sha256") != generation_sha256:
            raise BenchmarkConsolidationError("Stored generation configuration hash mismatch")
        if stored_request.get("condition") != condition:
            raise BenchmarkConsolidationError("Stored scoring condition mismatch")
        if stored_request.get("model") != model.to_dict():
            raise BenchmarkConsolidationError("Stored scoring model identity mismatch")
        if stored_request.get("generation") != generation.to_dict():
            raise BenchmarkConsolidationError("Stored scoring generation settings mismatch")
        if stored_request.get("essay_text_sha256") != identity.essay_text_sha256:
            raise BenchmarkConsolidationError("Stored scoring essay hash mismatch")
        if stored_request.get("prompt_sha256") != identity.prompt_sha256:
            raise BenchmarkConsolidationError("Stored scoring prompt hash mismatch")
        try:
            checkpoint = store.verify_checkpoint_integrity(identity.request_id)
        except Exception as exc:
            raise BenchmarkConsolidationError(
                "T03 scoring checkpoint failed integrity verification"
            ) from exc
        if store.load_inflight(identity.request_id) is not None:
            raise BenchmarkConsolidationError(
                "Completed benchmark request still has an active scoring inflight marker"
            )
        if checkpoint.get("status") != record.get("status"):
            raise BenchmarkConsolidationError("Scoring checkpoint status differs from request record")
        if bool(checkpoint.get("completed")) != bool(record.get("completed")):
            raise BenchmarkConsolidationError("Scoring checkpoint completed flag differs from request record")
        if checkpoint.get("selected_attempt") != record.get("selected_attempt_number"):
            raise BenchmarkConsolidationError("Scoring checkpoint selected attempt differs from request record")
        if checkpoint.get("backend_call_count") != record.get("backend_call_count"):
            raise BenchmarkConsolidationError("Scoring checkpoint backend call count differs from request record")
        if checkpoint.get("transport_retry_count") != record.get("transport_retry_count"):
            raise BenchmarkConsolidationError("Scoring checkpoint transport retry count differs from request record")
        if checkpoint.get("regeneration_count") != record.get("regeneration_count"):
            raise BenchmarkConsolidationError("Scoring checkpoint regeneration count differs from request record")
        attempts = store.load_attempts(identity.request_id)
        if len(attempts) != checkpoint.get("attempt_count"):
            raise BenchmarkConsolidationError("Scoring checkpoint attempt count mismatch")
        if int(checkpoint.get("attempt_count", -1)) != sum(
            int(value)
            for value in (record.get("attempt_status_counts") or {}).values()
        ):
            raise BenchmarkConsolidationError(
                "Scoring checkpoint attempt count differs from request attempt-status counts"
            )
        persisted_attempt_statuses: dict[str, int] = {}
        persisted_backend_failure_codes: dict[str, int] = {}
        persisted_truncations = 0
        for attempt in attempts:
            response = attempt.get("backend_response")
            if not isinstance(response, Mapping):
                raise BenchmarkConsolidationError("Persisted scoring attempt lacks backend response")
            status = str(response.get("status"))
            persisted_attempt_statuses[status] = persisted_attempt_statuses.get(status, 0) + 1
            if status == "truncation":
                persisted_truncations += 1
            failure = response.get("failure")
            if isinstance(failure, Mapping):
                code = str(failure.get("code"))
                persisted_backend_failure_codes[code] = (
                    persisted_backend_failure_codes.get(code, 0) + 1
                )
        if persisted_attempt_statuses != dict(record.get("attempt_status_counts") or {}):
            raise BenchmarkConsolidationError(
                "Request attempt-status counts differ from persisted scoring attempts"
            )
        if persisted_backend_failure_codes != dict(
            record.get("backend_failure_code_counts") or {}
        ):
            raise BenchmarkConsolidationError(
                "Request backend failure codes differ from persisted scoring attempts"
            )
        if persisted_truncations != int(record.get("truncated_attempt_count", -1)):
            raise BenchmarkConsolidationError(
                "Request truncation count differs from persisted scoring attempts"
            )
        if bool(record.get("terminal_failure")) == bool(checkpoint.get("completed")):
            raise BenchmarkConsolidationError("Request completion/failure classification inconsistency")
        if record.get("selected_attempt_number") != checkpoint.get("selected_attempt"):
            raise BenchmarkConsolidationError("Scoring selected attempt mismatch")
        if bool(record.get("completed")):
            result_document = store.load_result(identity.request_id)
            if result_document is None:
                raise BenchmarkConsolidationError(
                    "Completed benchmark request is missing its stored scoring result"
                )
            if result_document.get("request_id") != identity.request_id:
                raise BenchmarkConsolidationError("Stored scoring result document request_id mismatch")
            result_identity = result_document.get("identity")
            if not isinstance(result_identity, Mapping) or result_identity.get("request_id") != identity.request_id:
                raise BenchmarkConsolidationError("Stored scoring result identity mismatch")
            stored_result = result_document.get("result")
            if not isinstance(stored_result, Mapping):
                raise BenchmarkConsolidationError("Stored scoring result payload is missing")
            if stored_result.get("condition") != condition:
                raise BenchmarkConsolidationError("Stored scoring result condition mismatch")
            if stored_result.get("configuration_sha256") != scoring_sha256:
                raise BenchmarkConsolidationError("Stored scoring result configuration hash mismatch")
            if stored_result.get("expected_payload_sha256") != request.configuration.condition_payload_sha256[condition]:
                raise BenchmarkConsolidationError("Stored scoring result expected payload hash mismatch")
            criterion_values = stored_result.get("criteria")
            criteria = list(criterion_values.values()) if isinstance(criterion_values, Mapping) else []
            score_available_count = sum(
                1
                for criterion in criteria
                if isinstance(criterion, Mapping) and bool(criterion.get("score_available"))
            )
            persisted_all_scores = bool(stored_result.get("all_scores_available"))
            persisted_schema = bool(stored_result.get("top_level_valid")) and bool(
                stored_result.get("all_format_valid")
            )
            persisted_exact_quotes = bool(stored_result.get("all_evidence_valid"))
            persisted_full = (
                persisted_all_scores
                and bool(stored_result.get("all_format_valid"))
                and bool(stored_result.get("all_auxiliary_fields_valid"))
                and persisted_exact_quotes
            )
            if bool(record.get("all_scores_available")) != persisted_all_scores:
                raise BenchmarkConsolidationError("Score availability differs from persisted scoring result")
            if bool(record.get("schema_compliant")) != persisted_schema:
                raise BenchmarkConsolidationError("Schema compliance differs from persisted scoring result")
            if bool(record.get("exact_quote_authentic")) != persisted_exact_quotes:
                raise BenchmarkConsolidationError("Exact-quote authenticity differs from persisted scoring result")
            if bool(record.get("full_response_compliant")) != persisted_full:
                raise BenchmarkConsolidationError("Full response compliance differs from persisted scoring result")
            if int(record.get("score_available_count", -1)) != score_available_count:
                raise BenchmarkConsolidationError("Score availability count differs from persisted scoring result")
        elif (
            bool(record.get("all_scores_available"))
            or bool(record.get("schema_compliant"))
            or bool(record.get("exact_quote_authentic"))
            or bool(record.get("full_response_compliant"))
            or int(record.get("score_available_count", 0)) != 0
        ):
            raise BenchmarkConsolidationError(
                "Failed benchmark request carries positive compliance/score availability flags"
            )
        for timing_key in (
            "batch_generation_seconds_attributed",
            "extra_generation_seconds",
            "validation_persistence_seconds",
            "generation_seconds",
            "e2e_seconds",
        ):
            value = record.get(timing_key)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or float(value) < 0
            ):
                raise BenchmarkConsolidationError(
                    f"Request timing field {timing_key} must be finite and nonnegative"
                )
        validated_records.append(dict(record))
    return validated_records


def _format_rate(value: Any, count: int | None = None, total: int | None = None) -> str:
    if value is None:
        return "n/a"
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return "n/a"
    if count is not None and total is not None:
        return f"{numeric * 100:.2f}% ({count}/{total})"
    return f"{numeric * 100:.2f}%"


def _format_seconds(value: Any) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.4g} s"


def _gpu_configuration(
    runtime_configs: Sequence[Mapping[str, Any]],
    mode: str,
    worker_count: int,
    plan_extra: Mapping[str, Any],
) -> str:
    gpu_names: list[str] = []
    for runtime in runtime_configs:
        for name in runtime.get("gpu_names", []):
            if name not in gpu_names:
                gpu_names.append(str(name))
    per_worker_gpus = max(
        [int(runtime.get("gpu_count", 0) or 0) for runtime in runtime_configs]
        or [0]
    )
    total_gpus = per_worker_gpus * worker_count if mode == "replica" else max(
        per_worker_gpus, int(plan_extra.get("gpu_count", 0) or 0)
    )
    if not gpu_names:
        gpu_text = f"{total_gpus or 'unknown'} GPU(s), name unavailable"
    elif len(gpu_names) == 1 and total_gpus > 1:
        gpu_text = f"{total_gpus}x {gpu_names[0]}"
    else:
        gpu_text = ", ".join(gpu_names)
    quantization = plan_extra.get("quantization")
    compute = plan_extra.get("compute_dtype")
    if mode == "replica":
        return (
            f"{gpu_text}; {worker_count} independent replica worker(s) "
            f"(1 GPU each); {quantization} weights, {compute} compute"
        )
    return (
        f"{gpu_text}; 1 coordinated sharded worker across "
        f"{total_gpus} GPU(s); {quantization} weights, {compute} compute; "
        f"device_map={dict(plan_extra.get('device_map', {}))}"
    )


def _public_worker_record(
    index: int,
    manifest: Mapping[str, Any],
    summary: Mapping[str, Any],
    runtime: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "worker_index": index,
        "worker_count": manifest.get("worker_count"),
        "backend_id": manifest.get("backend_id"),
        "runtime_configuration": {
            key: runtime.get(key)
            for key in (
                "model_id",
                "model_revision",
                "tokenizer_revision",
                "chat_template_sha256",
                "chat_template_style",
                "enable_thinking",
                "quantization",
                "compute_dtype",
                "attn_implementation",
                "generation_extra",
                "configuration_sha256",
                "device_map",
                "gpu_names",
                "gpu_count",
                "load_seconds",
                "dependency_versions",
            )
        },
        "load_seconds": runtime.get("load_seconds"),
        "memory_peak": memory_peak_summary(summary.get("memory_peak")),
        "environment": summary.get("environment"),
        "invocation": summary.get("invocation"),
    }


def consolidate_benchmark(
    *,
    private_root: str | Path,
    run_id: str,
    model_key: str,
    execution_mode: str,
    expected_worker_count: int | None = None,
    protocol_path: str | Path | None = None,
    essay_counts: Sequence[int] = ESSAY_PROJECTION_COUNTS,
) -> dict[str, Any]:
    """Verify all workers and return a privacy-safe measured feasibility report."""
    assert_held_out_execution_disabled(protocol_path)
    spec = get_model_spec(model_key)
    validate_safe_component(run_id, "run_id")
    if execution_mode not in {"replica", "shard"}:
        raise BenchmarkConsolidationError("execution_mode must be 'replica' or 'shard'")
    if spec.min_gpus > 1 and execution_mode != "shard":
        raise BenchmarkConsolidationError(
            f"{spec.key} requires shard execution across multiple GPUs"
        )
    root = Path(private_root).expanduser()
    if root.is_symlink():
        raise BenchmarkConsolidationError("Private benchmark root must not be a symlink")
    root = root.resolve(strict=False)
    mode_dir = root / run_id / spec.key / execution_mode
    worker_dirs = _discover_worker_directories(
        mode_dir, expected_worker_count=expected_worker_count
    )
    worker_count = len(worker_dirs)
    manifests: list[dict[str, Any]] = []
    states: list[BenchmarkStateStore] = []
    summaries: list[dict[str, Any]] = []
    plans: list[BenchmarkPlan] = []
    generations: list[GenerationConfig] = []
    runtimes: list[dict[str, Any]] = []
    scoring_hash: str | None = None
    generation_hash: str | None = None
    runtime_hash: str | None = None
    scoring_context: SyntheticBenchmarkContext | None = None
    all_records: list[dict[str, Any]] = []
    cells_public: list[dict[str, Any]] = []
    observed_request_ids: list[str] = []
    total_expected_cells = 0

    for index, worker_dir in enumerate(worker_dirs):
        state = BenchmarkStateStore(worker_dir)
        manifest = state.load_manifest()
        if manifest is None:
            raise BenchmarkConsolidationError("Worker manifest is missing")
        manifest = _require_mapping(manifest, "worker manifest")
        if int(manifest.get("worker_index", -1)) != index:
            raise BenchmarkConsolidationError("Worker manifest index does not match directory")
        if int(manifest.get("worker_count", -1)) != worker_count:
            raise BenchmarkConsolidationError("Worker manifest worker_count is inconsistent")
        if manifest.get("run_id") != run_id:
            raise BenchmarkConsolidationError("Worker manifest run_id does not match request")
        if manifest.get("model_key") != spec.key:
            raise BenchmarkConsolidationError("Worker manifest model_key does not match request")
        if manifest.get("execution_mode") != execution_mode:
            raise BenchmarkConsolidationError("Worker manifest execution_mode does not match request")
        if manifest.get("synthetic_only") is not True or manifest.get("held_out_execution_authorized") is not False:
            raise BenchmarkConsolidationError("Worker manifest violates synthetic-only/held-out lock policy")
        if manifest.get("quality_metrics_computed") is not False:
            raise BenchmarkConsolidationError("Worker manifest claims quality metrics were computed on synthetic data")
        provenance = _require_mapping(manifest.get("synthetic_provenance"), "synthetic provenance")
        if (
            provenance.get("dataset_kind") != "synthetic_placeholder"
            or provenance.get("official_rubric_used") is not False
            or provenance.get("student_essays_used") is not False
            or provenance.get("held_out_data_used") is not False
            or provenance.get("quality_metrics_computed") is not False
            or provenance.get("dataset_version") != SYNTHETIC_DATASET_VERSION
        ):
            raise BenchmarkConsolidationError("Worker synthetic provenance asserts a non-synthetic source")
        plan = _reconstruct_plan(manifest)
        generation = _reconstruct_generation_config(manifest)
        if plan.model_key != spec.key or plan.execution_mode != execution_mode or plan.worker_index != index or plan.worker_count != worker_count:
            raise BenchmarkConsolidationError("Reconstructed plan disagrees with manifest identity")
        identity = _require_mapping(manifest.get("model_identity"), "model identity")
        if identity != {"model_id": spec.model_id, "revision": spec.revision}:
            raise BenchmarkConsolidationError("Worker manifest model identity differs from model registry")
        runtime = _validate_runtime_config(manifest, generation, spec)
        context = build_synthetic_context(workload_tokens=plan.workload_tokens)
        assert_synthetic_only(context)
        if context.configuration.configuration_sha256 != manifest.get("scoring_configuration_sha256"):
            raise BenchmarkConsolidationError("Worker scoring configuration hash does not match the synthetic benchmark context")
        expected_cells = _expected_cells_for_worker(
            plan,
            generation_configuration_sha256=manifest["generation_configuration_sha256"],
            scoring_configuration_sha256=manifest["scoring_configuration_sha256"],
        )
        _check_no_unfinished_worker_state(state, expected_cells)
        completed = state.load_all_cell_results()
        if set(completed) != set(expected_cells):
            raise BenchmarkConsolidationError("Completed benchmark cells do not exactly cover the deterministic plan")
        summary = state.load_summary()
        if summary is None:
            raise BenchmarkConsolidationError("Worker summary is missing")
        summary = _require_mapping(summary, "worker summary")

        # Cross-worker consistency
        if scoring_hash is None:
            scoring_hash = manifest["scoring_configuration_sha256"]
            scoring_context = context
            generation_hash = manifest["generation_configuration_sha256"]
            runtime_hash = runtime["configuration_sha256"]
        else:
            if manifest["scoring_configuration_sha256"] != scoring_hash:
                raise BenchmarkConsolidationError("Workers disagree on the scoring configuration")
            if manifest["generation_configuration_sha256"] != generation_hash:
                raise BenchmarkConsolidationError("Workers disagree on the generation configuration")
            if runtime["configuration_sha256"] != runtime_hash:
                raise BenchmarkConsolidationError("Workers disagree on effective model runtime identity")
        if generation_hash != generation.configuration_sha256():
            raise BenchmarkConsolidationError("Workers disagree on effective generation configuration")
        assert scoring_context is not None
        if context.configuration.configuration_sha256 != scoring_context.configuration.configuration_sha256:
            raise BenchmarkConsolidationError("Workers disagree on the synthetic scoring payloads")

        model = ModelIdentity(spec.model_id, spec.revision)
        plan_units = plan.assigned_units()
        if manifest.get("assigned_units") != [[target, condition, repeat] for target, condition, repeat in plan_units]:
            raise BenchmarkConsolidationError("Worker manifest assigned units do not match its plan partition")

        for batch_size in plan.batch_sizes:
            store = ScoringResultStore(worker_dir / f"batch_{batch_size}" / "scoring", private_root=True)
            for group in plan.batch_groups(batch_size):
                cell_id = cell_id_for(
                    batch_size=batch_size,
                    units=group,
                    model_key=plan.model_key,
                    generation_config_sha256=manifest["generation_configuration_sha256"],
                    scoring_configuration_sha256=manifest["scoring_configuration_sha256"],
                )
                cell_result = completed[cell_id]
                records = _validate_cell_result(
                    state=state,
                    store=store,
                    cell_id=cell_id,
                    batch_size=batch_size,
                    units=group,
                    result=cell_result,
                    context=context,
                    manifest=manifest,
                    model=model,
                    generation=generation,
                    generation_sha256=manifest["generation_configuration_sha256"],
                    scoring_sha256=manifest["scoring_configuration_sha256"],
                    model_key=plan.model_key,
                )
                all_records.extend(records)
                for record in records:
                    observed_request_ids.append(record["request_id"])
                cells_public.append(
                    {
                        "cell_id_sha256": cell_id,
                        "worker_index": index,
                        "batch_size": batch_size,
                        "unit_count": len(group),
                        "workload_targets": sorted({target for target, _, _ in group}),
                        "conditions": sorted({condition for _, condition, _ in group}),
                        "batch_generation_seconds": cell_result.get("batch_generation_seconds"),
                    }
                )

        expected_request_ids_for_worker: list[str] = []
        for unit in plan_units:
            _req, req_identity, _backend_req = _expected_request_data(
                context, unit, model=model, generation=generation
            )
            expected_request_ids_for_worker.append(req_identity.request_id)
        if len(set(expected_request_ids_for_worker)) != len(expected_request_ids_for_worker):
            raise BenchmarkConsolidationError("Duplicate request identities in worker plan")

        manifests.append(dict(manifest))
        states.append(state)
        summaries.append(dict(summary))
        plans.append(plan)
        generations.append(generation)
        runtimes.append(runtime)
        total_expected_cells += len(expected_cells)

    # Verify disjoint complete coverage across worker stores.
    worker_units_from_manifests = {
        int(manifest["worker_index"]): [
            (int(unit[0]), str(unit[1]), int(unit[2]))
            for unit in manifest["assigned_units"]
        ]
        for manifest in manifests
    }
    canonical_plan = plans[0]
    verify_partition_completeness(
        worker_units_from_manifests,
        worker_count=worker_count,
        expected_units=canonical_plan.all_units(),
    )
    # Each batch-size sweep must cover every planned work unit exactly once
    # across the disjoint worker partition; the same logical request is
    # intentionally re-measured for each batch size.
    model = ModelIdentity(spec.model_id, spec.revision)
    canonical_generation = generations[0]
    expected_request_ids_all_units = [
        _expected_request_data(
            scoring_context, unit, model=model, generation=canonical_generation
        )[1].request_id
        for unit in canonical_plan.all_units()
    ]
    if len(set(expected_request_ids_all_units)) != len(expected_request_ids_all_units):
        raise BenchmarkConsolidationError("Planned logical request identities are not unique")
    for batch_size in canonical_plan.batch_sizes:
        bs_ids = [
            record["request_id"]
            for record in all_records
            if record.get("batch_size") == batch_size
        ]
        if len(bs_ids) != len(set(bs_ids)):
            raise BenchmarkConsolidationError(
                "Duplicate request identifiers within a batch-size benchmark sweep"
            )
        if set(bs_ids) != set(expected_request_ids_all_units) or len(bs_ids) != len(
            expected_request_ids_all_units
        ):
            raise BenchmarkConsolidationError(
                "Consolidated benchmark requests do not cover every planned request identity for a batch size"
            )
    if len(all_records) != len(expected_request_ids_all_units) * len(canonical_plan.batch_sizes):
        raise BenchmarkConsolidationError(
            "Consolidated request count differs from planned batch-size coverage"
        )

    # Aggregate measured metrics.
    overall_metrics = aggregate_request_records(all_records)
    metrics_by_batch_size: dict[str, Any] = {}
    projections_by_batch_size: dict[str, Any] = {}
    for batch_size in canonical_plan.batch_sizes:
        bs_records = [
            record for record in all_records if record.get("batch_size") == batch_size
        ]
        bs_metrics = aggregate_request_records(bs_records, batch_size=batch_size)
        metrics_by_batch_size[str(batch_size)] = bs_metrics
        max_load = max(float(runtime.get("load_seconds", 0.0)) for runtime in runtimes)
        projections_by_batch_size[str(batch_size)] = project_runtime(
            metrics=bs_metrics,
            load_seconds=max_load,
            worker_count=worker_count,
            execution_mode=execution_mode,
            essay_counts=essay_counts,
        )
    headline_batch = _select_headline_batch_size(metrics_by_batch_size)
    headline_metrics = metrics_by_batch_size[str(headline_batch)]
    max_load = max(float(runtime.get("load_seconds", 0.0)) for runtime in runtimes)
    headline_projection = project_runtime(
        metrics=headline_metrics,
        load_seconds=max_load,
        worker_count=worker_count,
        execution_mode=execution_mode,
        essay_counts=essay_counts,
    )

    memory_peaks = [summary.get("memory_peak") for summary in summaries]
    merged_memory = merge_memory_peaks(*memory_peaks)
    memory_summary = memory_peak_summary(merged_memory)
    worker_memory = {
        str(index): memory_peak_summary(summary.get("memory_peak"))
        for index, summary in enumerate(summaries)
    }

    # Environment records are already privacy-safe; keep per-worker records.
    worker_records = [
        _public_worker_record(index, manifest, summary, runtime)
        for index, (manifest, summary, runtime) in enumerate(
            zip(manifests, summaries, runtimes)
        )
    ]
    gpu_names: list[str] = []
    for runtime in runtimes:
        for name in runtime.get("gpu_names", []):
            if name not in gpu_names:
                gpu_names.append(str(name))
    gpu_configuration = _gpu_configuration(
        runtimes,
        execution_mode,
        worker_count,
        {
            "quantization": spec.quantization,
            "compute_dtype": spec.compute_dtype,
            "gpu_count": max(int(runtime.get("gpu_count", 0) or 0) for runtime in runtimes),
            "device_map": runtimes[0].get("device_map", {}),
        },
    )
    projection = headline_projection
    feasibility_row = _build_feasibility_row(
        spec=spec,
        model_key=spec.key,
        execution_mode=execution_mode,
        worker_count=worker_count,
        batch_size=headline_batch,
        gpu_configuration=gpu_configuration,
        memory_summary=memory_summary,
        metrics=headline_metrics,
        projection=projection,
    )
    projection_rows = _build_projection_rows(
        spec=spec,
        model_key=spec.key,
        execution_mode=execution_mode,
        worker_count=worker_count,
        gpu_configuration=gpu_configuration,
        projections_by_batch_size=projections_by_batch_size,
    )
    report: dict[str, Any] = {
        "schema_version": FEASIBILITY_REPORT_SCHEMA_VERSION,
        "status": "measured_synthetic_benchmark",
        "synthetic_only": True,
        "official_rubric_used": False,
        "student_essays_used": False,
        "held_out_execution_authorized": False,
        "quality_metrics_computed": False,
        "measured_vs_projected": {
            "measured": [
                "loading_seconds",
                "memory_peak",
                "initial_input_tokens",
                "initial_output_tokens",
                "batch_generation_seconds",
                "extra_retry_regeneration_seconds",
                "validation_persistence_seconds",
                "end_to_end_latency",
                "throughput",
                "score_availability",
                "schema_compliance",
                "exact_quote_authenticity",
                "full_response_compliance",
                "retry_truncation_failure_rates",
            ],
            "projected": [
                "runtime_for_100_200_300_500_1000_essays",
                "repeated_run_workload",
                "expected_transport_retries",
                "expected_regenerations",
                "loading_plus_checkpoint_overhead",
            ],
            "note": (
                "Measured metrics come from synthetic GPU benchmark requests. "
                "Runtime projections extrapolate those measurements to essay counts "
                "and are clearly marked basis=projected; they are not measured "
                "end-to-end experiment durations and contain no quality metrics."
            ),
        },
        "model": spec.to_public_dict(),
        "execution": {
            "run_id": run_id,
            "model_key": spec.key,
            "execution_mode": execution_mode,
            "worker_count": worker_count,
            "batch_sizes": list(canonical_plan.batch_sizes),
            "workload_tokens": list(canonical_plan.workload_tokens),
            "conditions": list(canonical_plan.conditions),
            "repeats": canonical_plan.repeats,
            "max_new_tokens": canonical_plan.max_new_tokens,
            "seed": canonical_plan.seed,
            "headline_batch_size": headline_batch,
            "generation_configuration_sha256": generation_hash,
            "scoring_configuration_sha256": scoring_hash,
            "runtime_configuration_sha256": runtime_hash,
            "gpu_configuration": gpu_configuration,
            "gpu_names": gpu_names,
            "workers": worker_records,
        },
        "synthetic_provenance": dict(manifests[0]["synthetic_provenance"]),
        "verified_completeness": {
            "worker_count": worker_count,
            "expected_cells": total_expected_cells,
            "completed_cells": len(cells_public),
            "request_count": len(all_records),
            "unique_request_count": len(set(observed_request_ids)),
            "disjoint_worker_units": True,
            "checkpoint_verification": "all_passed",
            "staging_markers_cleared": True,
        },
        "memory": {
            **memory_summary,
            "by_worker": worker_memory,
            "note": (
                "Peak CUDA allocator statistics from loaded runtime and inference; "
                "per-worker device indices are local to each worker process in replica "
                "mode and may not sum across workers."
            ),
        },
        "metrics": {
            "overall": overall_metrics,
            "by_batch_size": metrics_by_batch_size,
            "headline_batch_size": headline_batch,
        },
        "projections": {
            "basis": "projected_from_measured_synthetic_benchmark",
            "headline_batch_size": headline_batch,
            "headline": headline_projection,
            "by_batch_size": projections_by_batch_size,
        },
        "feasibility_table_columns": list(FEASIBILITY_COLUMNS),
        "feasibility_rows": [feasibility_row],
        "feasibility_markdown": build_markdown_table(
            [feasibility_row], FEASIBILITY_COLUMNS
        ),
        "projection_table_columns": list(PROJECTION_COLUMNS),
        "projection_rows": projection_rows,
        "projection_markdown": build_markdown_table(
            projection_rows, PROJECTION_COLUMNS
        ),
        "cells": sorted(
            cells_public,
            key=lambda item: (
                int(item["worker_index"]),
                int(item["batch_size"]),
                str(item["cell_id_sha256"]),
            ),
        ),
    }
    assert_no_quality_metrics_in_report(report)
    assert_public_payload_safe(report, context="T04 feasibility report")
    return report


def _select_headline_batch_size(metrics_by_batch_size: Mapping[str, Any]) -> int:
    candidates: list[tuple[float, int]] = []
    for key, metrics in metrics_by_batch_size.items():
        throughput = metrics.get("throughput", {}).get("output_tokens_per_second")
        score = float(throughput) if throughput is not None else -1.0
        candidates.append((score, int(key)))
    # Highest measured output-token throughput, tie-break larger batch then smallest.
    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return candidates[0][1]


def _build_feasibility_row(
    *,
    spec: Any,
    model_key: str,
    execution_mode: str,
    worker_count: int,
    batch_size: int,
    gpu_configuration: str,
    memory_summary: Mapping[str, Any],
    metrics: Mapping[str, Any],
    projection: Mapping[str, Any],
) -> dict[str, str]:
    peak = memory_summary
    if peak.get("available"):
        peak_text = (
            f"{peak['total_max_allocated_gib']:.3f} GiB allocated / "
            f"{peak['total_max_reserved_gib']:.3f} GiB reserved"
        )
    else:
        peak_text = "measured peak VRAM unavailable"
    throughput = metrics["throughput"]
    tok_s = throughput.get("output_tokens_per_second")
    req_s = throughput.get("requests_per_second")
    throughput_text = (
        f"{tok_s:.2f} output tokens/s; {req_s:.3f} req/s (batch_size={batch_size})"
        if tok_s is not None and req_s is not None
        else "n/a"
    )
    latency = metrics["latency_seconds"]
    median_e2e = latency["e2e"]["median"]
    p90_e2e = latency["e2e"]["p90"]
    median_text = (
        f"{median_e2e:.4g} s e2e (generation {latency['generation']['median']:.4g} s; "
        f"validation/persistence {latency['validation_persistence']['median']:.4g} s)"
        if median_e2e is not None
        else "n/a"
    )
    p90_text = f"{p90_e2e:.4g} s e2e" if p90_e2e is not None else "n/a"
    availability = metrics["availability"]
    count = int(metrics["request_count"])
    projected_text = "projected runtime unavailable"
    if projection.get("available"):
        parts = []
        for entry in projection.get("projections", []):
            parts.append(f"{entry['essay_count']}={entry['total_minutes']:.1f} min")
        projected_text = (
            "; ".join(parts)
            + " (projected from synthetic benchmark; includes loading, 3 conditions, "
            "repeat runs, retries and checkpoint overhead)"
        )
    return {
        "Model": f"{spec.model_id} ({model_key}); {execution_mode}, workers={worker_count}",
        "GPU configuration": gpu_configuration,
        "Peak VRAM": peak_text,
        "Throughput": throughput_text,
        "Median latency": median_text,
        "P90 latency": p90_text,
        "Score availability": _format_rate(
            availability.get("all_scores_available_rate"),
            availability.get("all_scores_available_count"),
            count,
        ),
        "Schema compliance": _format_rate(
            availability.get("schema_compliance_rate"),
            availability.get("schema_compliant_count"),
            count,
        ),
        "Projected runtime": projected_text,
    }


def _build_projection_rows(
    *,
    spec: Any,
    model_key: str,
    execution_mode: str,
    worker_count: int,
    gpu_configuration: str,
    projections_by_batch_size: Mapping[str, Any],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for batch_size in sorted(int(key) for key in projections_by_batch_size):
        projection = projections_by_batch_size[str(batch_size)]
        if not projection.get("available"):
            continue
        for entry in projection["projections"]:
            rows.append(
                {
                    "Model": f"{spec.model_id} ({model_key}); {execution_mode}, workers={worker_count}",
                    "GPU configuration": gpu_configuration,
                    "Batch size": batch_size,
                    "Essay count": entry["essay_count"],
                    "Basis": entry["basis"],
                    "Base requests": entry["base_requests"],
                    "Repeated-run requests": entry["repeated_run_requests"],
                    "Total requests": entry["total_requests"],
                    "Expected extra retry/regeneration calls": entry[
                        "expected_extra_retry_regeneration_calls"
                    ],
                    "Loading seconds": entry["loading_seconds"],
                    "Generation seconds": entry["generation_seconds"],
                    "Retry/regeneration seconds": entry["retry_regeneration_seconds"],
                    "Checkpoint validation/persistence seconds": entry[
                        "checkpoint_validation_persistence_seconds"
                    ],
                    "Total seconds": entry["total_seconds"],
                    "Total minutes": entry["total_minutes"],
                    "Total hours": entry["total_hours"],
                }
            )
    return rows


def _escape_markdown_cell(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def build_markdown_table(rows: Sequence[Mapping[str, Any]], columns: Sequence[str]) -> str:
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(_escape_markdown_cell(row.get(column, "")) for column in columns)
            + " |"
        )
    return "\n".join(lines) + "\n"


def write_feasibility_exports(
    report: Mapping[str, Any],
    output_dir: str | Path,
) -> dict[str, Path]:
    """Write public aggregate JSON/Markdown reports and optionally CSV tables."""
    assert_public_payload_safe(report, context="T04 feasibility export")
    assert_no_quality_metrics_in_report(report)
    destination = _validate_public_output_path(Path(output_dir))
    destination.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    aggregate_path = destination / "benchmark_aggregate.json"
    write_public_json(aggregate_path, report)
    paths["aggregate_json"] = aggregate_path
    feasibility_json = destination / "feasibility_report.json"
    write_public_json(
        feasibility_json,
        {
            "schema_version": report.get("schema_version"),
            "status": report.get("status"),
            "synthetic_only": True,
            "official_rubric_used": False,
            "student_essays_used": False,
            "held_out_execution_authorized": False,
            "quality_metrics_computed": False,
            "measured_vs_projected": report.get("measured_vs_projected"),
            "model": report.get("model"),
            "execution": {
                key: report.get("execution", {}).get(key)
                for key in (
                    "run_id",
                    "model_key",
                    "execution_mode",
                    "worker_count",
                    "batch_sizes",
                    "workload_tokens",
                    "conditions",
                    "repeats",
                    "max_new_tokens",
                    "seed",
                    "headline_batch_size",
                    "generation_configuration_sha256",
                    "scoring_configuration_sha256",
                    "runtime_configuration_sha256",
                    "gpu_configuration",
                    "gpu_names",
                )
            },
            "memory": report.get("memory"),
            "metrics": report.get("metrics"),
            "projections": report.get("projections"),
            "feasibility_table_columns": report.get("feasibility_table_columns"),
            "feasibility_table_rows": report.get("feasibility_rows"),
            "feasibility_markdown": report.get("feasibility_markdown"),
            "projection_table_columns": report.get("projection_table_columns"),
            "projection_table_rows": report.get("projection_rows"),
            "projection_markdown": report.get("projection_markdown"),
            "verified_completeness": report.get("verified_completeness"),
            "synthetic_provenance": report.get("synthetic_provenance"),
        },
    )
    paths["feasibility_json"] = feasibility_json
    table_path = destination / "feasibility_table.md"
    write_public_text(
        table_path,
        "# T04 synthetic GPU feasibility report\n\n"
        + "Status: measured synthetic benchmark (not real student essays; no quality metrics).\n\n"
        + str(report.get("feasibility_markdown", ""))
        + "\n## Runtime projections\n\n"
        + "All rows below have `basis=projected` and extrapolate measured synthetic "
        + "benchmark throughput/latency/loading/retry/checkpoint overhead. They are "
        + "not measured experiment durations.\n\n"
        + str(report.get("projection_markdown", "")),
    )
    paths["feasibility_markdown"] = table_path
    # CSV is convenient for cloud artifact download; .gitignore excludes *.csv.
    feasibility_csv = destination / "feasibility_table.csv"
    rows = report.get("feasibility_rows") or []
    columns = report.get("feasibility_table_columns") or FEASIBILITY_COLUMNS
    with feasibility_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in columns})
    paths["feasibility_csv"] = feasibility_csv
    projection_csv = destination / "projection_table.csv"
    projection_rows = report.get("projection_rows") or []
    projection_columns = report.get("projection_table_columns") or PROJECTION_COLUMNS
    with projection_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(projection_columns), extrasaction="ignore")
        writer.writeheader()
        for row in projection_rows:
            writer.writerow({column: row.get(column, "") for column in projection_columns})
    paths["projection_csv"] = projection_csv
    return paths


def build_pending_feasibility_report(*, reason: str | None = None) -> dict[str, Any]:
    """Return a clearly labelled pending report when no cloud GPU run exists."""
    rows = []
    for key in MODEL_ORDER:
        spec = MODEL_SPECS[key]
        gpu = (
            "2x T4 sharded (planned)" if spec.min_gpus > 1 else "1x T4 independent replica (planned)"
        )
        rows.append(
            {
                "Model": spec.model_id,
                "GPU configuration": gpu,
                "Peak VRAM": "pending cloud GPU measurement",
                "Throughput": "pending cloud GPU measurement",
                "Median latency": "pending cloud GPU measurement",
                "P90 latency": "pending cloud GPU measurement",
                "Score availability": "pending cloud GPU measurement",
                "Schema compliance": "pending cloud GPU measurement",
                "Projected runtime": "pending cloud GPU measurement",
            }
        )
    report = {
        "schema_version": PENDING_REPORT_SCHEMA_VERSION,
        "status": "pending_cloud_gpu_benchmark",
        "synthetic_only": True,
        "official_rubric_used": False,
        "student_essays_used": False,
        "held_out_execution_authorized": False,
        "quality_metrics_computed": False,
        "reason": reason
        or (
            "PENDING cloud GPU execution: no cloud GPU benchmark measurements "
            "exist in the repository. Execute the prepared Kaggle/Colab notebooks "
            "or scripts on Tesla T4 hardware, export aggregates privately, and "
            "consolidate them; do not fabricate feasibility numbers."
        ),
        "models_pending": [MODEL_SPECS[key].to_public_dict() for key in MODEL_ORDER],
        "measured_vs_projected": {
            "measured": [],
            "projected": [],
            "note": "No measurements yet; no projections are computed without measured inputs.",
        },
        "feasibility_table_columns": list(FEASIBILITY_COLUMNS),
        "feasibility_rows": rows,
        "feasibility_markdown": build_markdown_table(rows, FEASIBILITY_COLUMNS),
        "candidate_execution_instructions": [
            "Verify the environment with scripts/cloud/verify_gpu_environment.py on a Tesla T4 runtime.",
            "Run scripts/cloud/install_gpu_stack.sh inside the disposable cloud runtime only.",
            "Run the per-model benchmark scripts/notebooks; keep raw responses under private storage.",
            "Consolidate with scripts/consolidate_benchmark.py and commit only privacy-safe aggregates.",
        ],
    }
    assert_public_payload_safe(report, context="T04 pending report")
    return report


def write_pending_feasibility_report(
    *, output_dir: str | Path, reason: str | None = None
) -> dict[str, Path]:
    report = build_pending_feasibility_report(reason=reason)
    destination = _validate_public_output_path(Path(output_dir))
    destination.mkdir(parents=True, exist_ok=True)
    json_path = destination / "T04_feasibility_pending.json"
    write_public_json(json_path, report)
    md_path = destination / "T04_feasibility_pending.md"
    write_public_text(
        md_path,
        "# T04 GPU feasibility report — PENDING CLOUD EXECUTION\n\n"
        + f"Status: `{report['status']}`\n\n"
        + f"Reason: {report['reason']}\n\n"
        + report["feasibility_markdown"],
    )
    return {"json": json_path, "markdown": md_path}
