"""End-to-end local mocked tests for the synthetic T04 benchmark pipeline.

Uses deterministic fake inference backends and synthetic essays only. No model
weights are loaded and no real student or held-out text is accepted. Covers
runner/orchestrator integration, retries/regeneration/failure rates, batching,
crash recovery, disjoint worker consolidation, sharded execution, runtime
projections, privacy-safe exports and held-out execution lockouts.
"""

from __future__ import annotations

import csv
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import pytest

from aes.backends.base import (
    BackendRequest,
    BackendResponse,
    ExecutionStatus,
    FailureKind,
    GenerationConfig,
    InferenceBackend,
    ModelIdentity,
    permanent_failure,
    resource_failure,
    success_response,
    transient_failure,
    truncation_response,
)
from aes.backends.hf_models import MODEL_ORDER, get_model_spec
from aes.backends.huggingface import ModelRuntimeConfig
from aes.benchmark.aggregation import (
    FEASIBILITY_COLUMNS,
    PROJECTION_COLUMNS,
    BenchmarkConsolidationError,
    build_pending_feasibility_report,
    consolidate_benchmark,
    write_feasibility_exports,
    write_pending_feasibility_report,
)
from aes.benchmark.metrics import aggregate_request_records, project_runtime
from aes.benchmark.plan import (
    ALLOWED_BATCH_SIZES,
    APPROVED_MAX_NEW_TOKENS,
    APPROVED_SEED,
    BenchmarkPlan,
    BenchmarkPlanError,
    HeldOutExecutionLockedError,
    SyntheticOnlyViolation,
    assert_held_out_execution_disabled,
    assert_no_quality_metrics_in_report,
    assert_synthetic_only,
    cell_id_for,
    verify_partition_completeness,
)
from aes.benchmark.replay import backend_request_key
from aes.benchmark.runner import (
    BenchmarkBackendInvocationError,
    BenchmarkRunner,
)
from aes.benchmark.state import (
    BenchmarkAmbiguousRecoveryError,
    BenchmarkStateStore,
)
from aes.benchmark.synthetic import (
    SYNTHETIC_WORKLOAD_TOKEN_TARGETS,
    build_synthetic_context,
    synthetic_response,
    verify_synthetic_prompt_integrity,
)
from aes.canonical_json import sha256_text
from aes.config import load_protocol
from aes.data.privacy import PrivacyViolationError, assert_public_payload_safe
from aes.rubrics.conditions import OFFICIAL_CANONICAL_RUBRIC_SHA256
from aes.scoring import BackoffPolicy

REPO_ROOT = Path(__file__).resolve().parents[1]
_QUOTE_PATTERN = re.compile(
    r"Synthetic benchmark essay \d+ begins with a verifiable observation\."
)


class FakeBenchmarkBackend(InferenceBackend):
    """Deterministic fake backend returning schema-valid synthetic responses."""

    def __init__(
        self,
        model_key: str = "qwen3-14b",
        *,
        delay_seconds: float = 0.003,
        extra_delay_seconds: float = 0.002,
        scenarios: Sequence[str] = (),
        gpu_count: int = 1,
        gpu_names: Sequence[str] = ("Tesla T4",),
        device_map: Mapping[str, Any] | None = None,
        load_seconds: float = 7.5,
        raise_batch: bool = False,
        raise_message: str = "SECRET backend failure detail",
    ) -> None:
        self.spec = get_model_spec(model_key)
        self.delay_seconds = float(delay_seconds)
        self.extra_delay_seconds = float(extra_delay_seconds)
        self.scenarios = tuple(scenarios)
        self.gpu_count = int(gpu_count)
        self.raise_batch = bool(raise_batch)
        self.raise_message = raise_message
        template_hash = sha256_text(f"fake-native-template:{self.spec.key}")
        generation_extra = {
            "enable_thinking": self.spec.enable_thinking,
            "chat_template_sha256": template_hash,
            "chat_template_style": self.spec.chat_template_style,
            "quantization": self.spec.quantization,
            "compute_dtype": self.spec.compute_dtype,
            "attn_implementation": self.spec.attn_implementation,
        }
        if device_map is None:
            device_map = (
                {"": 0}
                if self.gpu_count == 1
                else {
                    "model.embed_tokens": 0,
                    "model.layers.0": 1,
                }
            )
        self.runtime_config = ModelRuntimeConfig(
            model_id=self.spec.model_id,
            model_revision=self.spec.revision,
            tokenizer_revision=self.spec.tokenizer_revision,
            chat_template_sha256=template_hash,
            chat_template_style=self.spec.chat_template_style,
            enable_thinking=self.spec.enable_thinking,
            quantization=self.spec.quantization,
            compute_dtype=self.spec.compute_dtype,
            attn_implementation=self.spec.attn_implementation,
            generation_extra=generation_extra,
            device_map=dict(device_map),
            gpu_names=tuple(gpu_names),
            gpu_count=self.gpu_count,
            load_seconds=float(load_seconds),
            dependency_versions={
                "torch": "2.9.1",
                "transformers": "4.57.6",
                "bitsandbytes": "0.48.2",
            },
            load_peak_memory={
                str(index): {
                    "max_allocated_bytes": 5 * 1024**3,
                    "max_reserved_bytes": 6 * 1024**3,
                }
                for index in range(self.gpu_count)
            },
        )
        self._generation_extra = generation_extra
        self._key_counts: dict[str, int] = {}
        self._key_order: list[str] = []
        self.generate_batch_calls = 0
        self.generate_calls = 0
        self.batch_request_sizes: list[int] = []

    @property
    def backend_id(self) -> str:
        return f"fake.benchmark.{self.spec.key}.{self.runtime_config.quantization}"

    def generation_config(
        self,
        *,
        max_new_tokens: int = 1024,
        repetition_penalty: float = 1.0,
        seed: int = 42,
    ) -> GenerationConfig:
        return GenerationConfig(
            do_sample=False,
            seed=seed,
            max_new_tokens=max_new_tokens,
            repetition_penalty=repetition_penalty,
            extra=dict(self._generation_extra),
        )

    def reset_peak_memory(self) -> None:
        return None

    def memory_snapshot(self) -> dict[str, dict[str, int]]:
        return {
            str(index): {
                "allocated_bytes": 4 * 1024**3,
                "reserved_bytes": 5 * 1024**3,
                "max_allocated_bytes": (7 + index) * 1024**3,
                "max_reserved_bytes": (8 + index) * 1024**3,
            }
            for index in range(self.gpu_count)
        }

    def _success(self, request: BackendRequest) -> BackendResponse:
        user_content = request.messages[1].content
        match = _QUOTE_PATTERN.search(user_content)
        if match is None:
            raise AssertionError("synthetic essay quote not found in user message")
        quote = match.group(0)
        raw = synthetic_response(quote, condition="full")
        input_tokens = max(1, len(user_content) // 4)
        output_tokens = max(1, len(raw) // 4)
        return success_response(
            raw,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_seconds=None,
            finish_reason="stop",
            metadata={"synthetic_only": True},
        )

    def _response_for(self, request: BackendRequest) -> BackendResponse:
        key = backend_request_key(request)
        count = self._key_counts.get(key, 0) + 1
        self._key_counts[key] = count
        if key not in self._key_order:
            self._key_order.append(key)
        if count > 1:
            return self._success(request)
        order = self._key_order.index(key)
        scenario = (
            self.scenarios[order] if order < len(self.scenarios) else "success"
        )
        if scenario == "transient_once":
            return transient_failure(
                "transport_error",
                "Transient synthetic transport failure",
            )
        if scenario == "truncation_once":
            return truncation_response(
                "partial synthetic truncated output",
                finish_reason="length",
            )
        if scenario == "permanent_failure":
            return permanent_failure(
                "permanent_request_error",
                "Permanent synthetic backend failure",
            )
        if scenario == "resource_failure":
            return resource_failure(
                "cuda_out_of_memory",
                "Synthetic resource exhaustion",
            )
        if scenario == "invalid_json_once":
            return success_response(
                "not valid json output",
                input_tokens=10,
                output_tokens=4,
                finish_reason="stop",
            )
        return self._success(request)

    def generate_batch(
        self, requests: Sequence[BackendRequest]
    ) -> list[BackendResponse]:
        requests = list(requests)
        self.generate_batch_calls += 1
        self.batch_request_sizes.append(len(requests))
        if self.raise_batch:
            raise RuntimeError(self.raise_message)
        if self.delay_seconds:
            import time

            time.sleep(self.delay_seconds)
        return [self._response_for(request) for request in requests]

    def generate(self, request: BackendRequest) -> BackendResponse:
        if not isinstance(request, BackendRequest):
            raise TypeError("request must be a BackendRequest")
        self.generate_calls += 1
        if self.extra_delay_seconds:
            import time

            time.sleep(self.extra_delay_seconds)
        return self._response_for(request)


def _plan(
    model_key: str = "qwen3-14b",
    *,
    execution_mode: str | None = None,
    batch_sizes: Sequence[int] = (1,),
    workload_tokens: Sequence[int] = (256,),
    repeats: int = 1,
    worker_index: int = 0,
    worker_count: int = 1,
) -> BenchmarkPlan:
    return BenchmarkPlan(
        model_key=model_key,
        execution_mode=execution_mode or get_model_spec(model_key).default_execution_mode,
        batch_sizes=tuple(batch_sizes),
        workload_tokens=tuple(workload_tokens),
        repeats=repeats,
        worker_index=worker_index,
        worker_count=worker_count,
    )


def _runner(
    tmp_path: Path,
    plan: BenchmarkPlan,
    backend: InferenceBackend,
    *,
    run_id: str = "test-run",
    allow_ambiguous_restart: bool = False,
    protocol_path: str | Path | None = None,
) -> BenchmarkRunner:
    return BenchmarkRunner(
        plan=plan,
        backend=backend,
        private_root=tmp_path / "private",
        run_id=run_id,
        context=build_synthetic_context(workload_tokens=plan.workload_tokens),
        environment={
            "schema_version": "aes.t04_environment.v1",
            "python_version": "test",
            "synthetic_only": True,
            "protocol": {"held_out_execution_authorized": False},
        },
        protocol_path=protocol_path,
        allow_ambiguous_restart=allow_ambiguous_restart,
        orchestrator_backoff=BackoffPolicy(
            base_seconds=0.0, factor=1.0, max_seconds=0.0
        ),
        sleep_fn=lambda _seconds: None,
    )


def _consolidate(
    tmp_path: Path,
    *,
    model_key: str = "qwen3-14b",
    execution_mode: str = "replica",
    run_id: str = "test-run",
    expected_workers: int | None = None,
) -> dict[str, Any]:
    return consolidate_benchmark(
        private_root=tmp_path / "private",
        run_id=run_id,
        model_key=model_key,
        execution_mode=execution_mode,
        expected_worker_count=expected_workers,
    )


def test_synthetic_context_condition_and_workload_integrity() -> None:
    context = build_synthetic_context()
    assert set(context.workloads) == set(SYNTHETIC_WORKLOAD_TOKEN_TARGETS)
    assert len({workload.essay_text for workload in context.workloads.values()}) == 4
    assert (
        context.configuration.canonical_rubric_sha256
        != OFFICIAL_CANONICAL_RUBRIC_SHA256
    )
    for target in SYNTHETIC_WORKLOAD_TOKEN_TARGETS:
        integrity = verify_synthetic_prompt_integrity(context, target_tokens=target)
        assert integrity["same_essay_across_conditions"] is True
        assert integrity["conditions"] == ["full", "names", "shuffled"]
    assert_synthetic_only(context)
    model = ModelIdentity(
        get_model_spec("qwen3-14b").model_id,
        get_model_spec("qwen3-14b").revision,
    )
    generation = GenerationConfig(
        do_sample=False,
        seed=APPROVED_SEED,
        max_new_tokens=APPROVED_MAX_NEW_TOKENS,
        repetition_penalty=1.0,
        extra={"enable_thinking": False},
    )
    requests = [
        context.request(
            target_tokens=512,
            condition=condition,
            repeat=1,
            model=model,
            generation=generation,
        )
        for condition in ("full", "names", "shuffled")
    ]
    assert len({request.essay_text for request in requests}) == 1
    assert len({request.writing_prompt for request in requests}) == 1
    assert len({request.generation.configuration_sha256() for request in requests}) == 1
    assert len({sha256_text(json.dumps(dict(request.rubric_payload), sort_keys=True)) for request in requests}) == 3
    provenance = context.public_provenance()
    assert provenance["official_rubric_used"] is False
    assert provenance["student_essays_used"] is False
    assert provenance["held_out_data_used"] is False
    assert provenance["quality_metrics_computed"] is False
    assert provenance["dataset_kind"] == "synthetic_placeholder"


def test_multi_worker_replica_benchmark_consolidation_and_privacy_exports(
    tmp_path: Path,
) -> None:
    plans = [
        _plan(
            "qwen3-14b",
            batch_sizes=(1, 2),
            workload_tokens=(256,),
            worker_index=index,
            worker_count=2,
        )
        for index in (0, 1)
    ]
    backends = [FakeBenchmarkBackend("qwen3-14b") for _ in range(2)]
    outcomes = []
    for plan, backend in zip(plans, backends):
        runner = _runner(tmp_path, plan, backend)
        outcome = runner.run()
        outcomes.append(outcome)
        assert outcome.to_public_dict()["synthetic_only"] is True
        assert outcome.expected_cell_count == len(runner._expected_cells)
        assert outcome.cells_completed_total == outcome.expected_cell_count
    assert sum(outcome.expected_cell_count for outcome in outcomes) == 5
    # Worker 0 owns units 0 and 2; worker 1 owns unit 1 (round-robin partition).
    assert plans[0].assigned_units() == ((256, "full", 1), (256, "shuffled", 1))
    assert plans[1].assigned_units() == ((256, "names", 1),)
    assert backends[0].batch_request_sizes == [1, 1, 2]
    assert backends[1].batch_request_sizes == [1, 1]

    report = _consolidate(tmp_path, expected_workers=2)
    assert report["status"] == "measured_synthetic_benchmark"
    assert report["synthetic_only"] is True
    assert report["official_rubric_used"] is False
    assert report["held_out_execution_authorized"] is False
    assert report["quality_metrics_computed"] is False
    completeness = report["verified_completeness"]
    assert completeness["worker_count"] == 2
    assert completeness["expected_cells"] == 5
    assert completeness["completed_cells"] == 5
    assert completeness["request_count"] == 6
    assert completeness["unique_request_count"] == 3
    assert completeness["disjoint_worker_units"] is True
    assert completeness["checkpoint_verification"] == "all_passed"
    assert completeness["staging_markers_cleared"] is True
    assert report["metrics"]["overall"]["request_count"] == 6
    assert report["metrics"]["overall"]["availability"]["all_scores_available_rate"] == 1.0
    assert report["metrics"]["overall"]["availability"]["schema_compliance_rate"] == 1.0
    assert report["metrics"]["overall"]["availability"]["exact_quote_authenticity_rate"] == 1.0
    assert report["metrics"]["overall"]["availability"]["full_response_compliance_rate"] == 1.0
    assert report["metrics"]["overall"]["throughput"]["output_tokens_per_second"] > 0
    assert report["metrics"]["overall"]["latency_seconds"]["e2e"]["median"] > 0
    assert report["metrics"]["by_batch_size"]["1"]["request_count"] == 3
    assert report["metrics"]["by_batch_size"]["2"]["request_count"] == 3
    memory = report["memory"]
    assert memory["available"] is True
    assert memory["total_max_allocated_gib"] == pytest.approx(7.0)
    assert memory["total_max_reserved_gib"] == pytest.approx(8.0)
    assert set(memory["by_worker"]) == {"0", "1"}

    assert report["feasibility_table_columns"] == list(FEASIBILITY_COLUMNS)
    assert len(report["feasibility_rows"]) == 1
    row = report["feasibility_rows"][0]
    assert set(row) == set(FEASIBILITY_COLUMNS)
    assert "Qwen/Qwen3-14B" in row["Model"]
    assert "2 independent replica worker(s)" in row["GPU configuration"]
    assert "2x Tesla T4" in row["GPU configuration"]
    assert "nf4 weights" in row["GPU configuration"]
    assert "float16 compute" in row["GPU configuration"]
    assert "7.000 GiB allocated" in row["Peak VRAM"]
    assert "8.000 GiB reserved" in row["Peak VRAM"]
    assert "output tokens/s" in row["Throughput"]
    assert "e2e" in row["Median latency"]
    headline_batch = report["metrics"]["headline_batch_size"]
    headline_count = report["metrics"]["by_batch_size"][str(headline_batch)][
        "request_count"
    ]
    assert row["Score availability"].startswith(
        f"100.00% ({headline_count}/{headline_count})"
    )
    assert row["Schema compliance"].startswith(
        f"100.00% ({headline_count}/{headline_count})"
    )
    assert "projected from synthetic benchmark" in row["Projected runtime"]

    projection = report["projections"]["headline"]
    assert projection["available"] is True
    assert projection["basis"] == "projected_from_measured_synthetic_benchmark"
    assert [entry["essay_count"] for entry in projection["projections"]] == [
        100,
        200,
        300,
        500,
        1000,
    ]
    for entry in projection["projections"]:
        n = entry["essay_count"]
        base = n * 3
        repeated = 2 * min(n, 50) * 3
        assert entry["basis"] == "projected"
        assert entry["base_requests"] == base
        assert entry["repeated_run_requests"] == repeated
        assert entry["total_requests"] == base + repeated
        assert entry["loading_seconds"] == pytest.approx(7.5)
        assert entry["total_seconds"] >= entry["loading_seconds"]
        assert entry["total_minutes"] == pytest.approx(entry["total_seconds"] / 60.0)
        assert entry["total_hours"] == pytest.approx(entry["total_seconds"] / 3600.0)
    assert report["measured_vs_projected"]["measured"]
    assert report["measured_vs_projected"]["projected"]
    assert len(report["projection_rows"]) == 10
    assert {row["Batch size"] for row in report["projection_rows"]} == {1, 2}
    assert report["projection_table_columns"] == list(PROJECTION_COLUMNS)

    # Public export: only aggregate files, no private path, essay text or raw output.
    export_dir = tmp_path / "exports"
    exported = write_feasibility_exports(report, export_dir)
    assert set(exported) == {
        "aggregate_json",
        "feasibility_json",
        "feasibility_markdown",
        "feasibility_csv",
        "projection_csv",
    }
    for path in exported.values():
        assert path.is_file()
        assert "private" not in path.relative_to(tmp_path).parts
    aggregate_payload = json.loads(exported["aggregate_json"].read_text())
    assert_public_payload_safe(aggregate_payload, context="test export")
    assert_no_quality_metrics_in_report(aggregate_payload)
    export_blob = "\n".join(
        path.read_text(encoding="utf-8")
        for path in exported.values()
        if path.suffix in {".json", ".md"}
    )
    assert str(tmp_path / "private") not in export_blob
    assert "Synthetic benchmark essay 256 begins" not in export_blob
    assert "SYNTHETIC-WORKLOAD-0256" not in export_blob
    assert "raw_text" not in export_blob
    assert "qwk" not in export_blob.lower()
    feasibility_row = json.loads(exported["feasibility_json"].read_text())
    assert feasibility_row["status"] == "measured_synthetic_benchmark"
    assert feasibility_row["quality_metrics_computed"] is False
    table = (export_dir / "feasibility_table.md").read_text()
    assert "| Model | GPU configuration | Peak VRAM |" in table
    assert "Runtime projections" in table
    with exported["feasibility_csv"].open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    assert list(rows[0]) == list(FEASIBILITY_COLUMNS)
    with exported["projection_csv"].open(encoding="utf-8", newline="") as handle:
        projection_rows = list(csv.DictReader(handle))
    assert len(projection_rows) == 10
    assert {row["Basis"] for row in projection_rows} == {"projected"}

    # Privacy guards reject exports into private/raw paths and missing workers.
    with pytest.raises(PrivacyViolationError):
        write_feasibility_exports(report, tmp_path / "private" / "exports")
    with pytest.raises(PrivacyViolationError):
        write_feasibility_exports(report, tmp_path / "notallowed" / "raw" / "out")
    with pytest.raises(BenchmarkConsolidationError):
        _consolidate(tmp_path, expected_workers=3)
    with pytest.raises(BenchmarkConsolidationError):
        _consolidate(tmp_path, model_key="qwen3-8b")


def test_shard_mode_uses_coordinated_two_gpu_worker_and_rejects_replica(
    tmp_path: Path,
) -> None:
    model_key = "qwen3-30b-a3b-instruct-2507"
    plan = _plan(
        model_key,
        execution_mode="shard",
        batch_sizes=(1,),
        workload_tokens=(256,),
        worker_count=1,
    )
    assert plan.assigned_units() == (
        (256, "full", 1),
        (256, "names", 1),
        (256, "shuffled", 1),
    )
    backend = FakeBenchmarkBackend(
        model_key,
        gpu_count=2,
        gpu_names=("Tesla T4", "Tesla T4"),
    )
    runner = _runner(tmp_path, plan, backend)
    outcome = runner.run()
    assert outcome.cells_completed_total == 3
    report = _consolidate(tmp_path, model_key=model_key, execution_mode="shard")
    row = report["feasibility_rows"][0]
    assert "1 coordinated sharded worker across 2 GPU(s)" in row["GPU configuration"]
    assert "device_map=" in row["GPU configuration"]
    assert "model.layers.0" in row["GPU configuration"]
    assert report["memory"]["total_max_allocated_gib"] == pytest.approx(15.0)
    assert set(report["memory"]["by_gpu"]) == {"0", "1"}

    with pytest.raises(BenchmarkPlanError):
        _plan(model_key, execution_mode="replica", batch_sizes=(1,))
    with pytest.raises(BenchmarkConsolidationError):
        _consolidate(tmp_path, model_key=model_key, execution_mode="replica")
    # A model planned for sharding cannot be replicated across worker directories.
    replica_plan = _plan(
        model_key,
        execution_mode="shard",
        batch_sizes=(1,),
        worker_index=0,
        worker_count=1,
    )
    assert replica_plan.execution_mode == "shard"
    with pytest.raises(BenchmarkConsolidationError):
        consolidate_benchmark(
            private_root=tmp_path / "private",
            run_id="test-run",
            model_key=model_key,
            execution_mode="shard",
            expected_worker_count=2,
        )


def test_transport_retry_regeneration_failure_rates_and_resume(
    tmp_path: Path,
) -> None:
    plan = _plan(
        "qwen3-8b",
        batch_sizes=(1,),
        workload_tokens=(256,),
        repeats=1,
    )
    backend = FakeBenchmarkBackend(
        "qwen3-8b",
        scenarios=("transient_once", "truncation_once", "permanent_failure"),
    )
    runner = _runner(tmp_path, plan, backend)
    outcome = runner.run()
    assert outcome.cells_executed_this_invocation == 3
    assert backend.generate_batch_calls == 3
    assert backend.generate_calls == 2
    assert backend.batch_request_sizes == [1, 1, 1]

    report = _consolidate(tmp_path, model_key="qwen3-8b")
    overall = report["metrics"]["overall"]
    assert overall["request_count"] == 3
    assert overall["completed_count"] == 2
    assert overall["failed_count"] == 1
    assert overall["attempt_count"] == 5
    assert overall["transport_retry_count"] == 1
    assert overall["regeneration_count"] == 1
    assert overall["extra_backend_call_count"] == 2
    assert overall["requests_with_transport_retry"] == 1
    assert overall["requests_with_regeneration"] == 1
    assert overall["requests_with_any_retry"] == 2
    assert overall["truncated_attempt_count"] == 1
    assert overall["requests_with_truncation"] == 1
    assert overall["attempt_status_counts"] == {
        "permanent_failure": 1,
        "success": 2,
        "transient_failure": 1,
        "truncation": 1,
    }
    assert overall["backend_failure_code_counts"] == {
        "output_truncated": 1,
        "permanent_request_error": 1,
        "transport_error": 1,
    }
    assert overall["availability"]["all_scores_available_count"] == 2
    assert overall["availability"]["all_scores_available_rate"] == pytest.approx(2 / 3)
    assert overall["availability"]["schema_compliance_rate"] == pytest.approx(2 / 3)
    assert overall["availability"]["exact_quote_authenticity_rate"] == pytest.approx(2 / 3)
    assert overall["availability"]["full_response_compliance_rate"] == pytest.approx(2 / 3)
    assert overall["rates"]["failure_rate"] == pytest.approx(1 / 3)
    assert overall["rates"]["truncation_attempt_rate"] == pytest.approx(1 / 5)
    assert overall["rates"]["requests_with_transport_retry_rate"] == pytest.approx(1 / 3)
    assert overall["rates"]["requests_with_regeneration_rate"] == pytest.approx(1 / 3)
    assert overall["throughput"]["total_extra_generation_seconds"] > 0
    assert report["projections"]["headline"]["available"] is True
    assumptions = report["projections"]["headline"]["assumptions"]
    assert assumptions["retry_call_seconds_basis"] == (
        "measured_extra_retry_regeneration_call_average"
    )
    assert assumptions["transport_retries_per_request_measured"] == pytest.approx(1 / 3)
    assert assumptions["regenerations_per_request_measured"] == pytest.approx(1 / 3)
    public_blob = json.dumps(report, sort_keys=True)
    assert "partial synthetic truncated output" not in public_blob
    assert "not valid json" not in public_blob
    assert "Synthetic benchmark essay" not in public_blob
    assert_public_payload_safe(report, context="retry report")

    # Re-running a fully completed worker store makes zero backend calls.
    backend_again = FakeBenchmarkBackend("qwen3-8b")
    runner_again = _runner(tmp_path, plan, backend_again)
    outcome_again = runner_again.run()
    assert outcome_again.cells_executed_this_invocation == 0
    assert outcome_again.cells_skipped_completed_this_invocation == 3
    assert outcome_again.cells_completed_total == 3
    assert backend_again.generate_batch_calls == 0
    assert backend_again.generate_calls == 0
    report_after_resume = _consolidate(tmp_path, model_key="qwen3-8b")
    assert report_after_resume["metrics"]["overall"]["request_count"] == 3
    assert report_after_resume["metrics"]["overall"]["failed_count"] == 1


def test_invalid_json_regeneration_uses_live_fallback_and_is_measured(
    tmp_path: Path,
) -> None:
    plan = _plan("qwen3-8b", batch_sizes=(1,), workload_tokens=(256,))
    backend = FakeBenchmarkBackend(
        "qwen3-8b",
        scenarios=("invalid_json_once",),
    )
    _runner(tmp_path, plan, backend).run()
    assert backend.generate_batch_calls == 3
    assert backend.generate_calls == 1
    report = _consolidate(tmp_path, model_key="qwen3-8b")
    overall = report["metrics"]["overall"]
    assert overall["completed_count"] == 3
    assert overall["failed_count"] == 0
    assert overall["regeneration_count"] == 1
    assert overall["transport_retry_count"] == 0
    assert overall["extra_backend_call_count"] == 1
    assert overall["requests_with_regeneration"] == 1
    first_cell = report["cells"][0]
    assert first_cell["cell_id_sha256"]


def test_crash_after_staged_responses_resumes_without_repeating_batch_call(
    tmp_path: Path,
) -> None:
    plan = _plan("qwen3-8b", batch_sizes=(2,), workload_tokens=(256,))
    backend = FakeBenchmarkBackend("qwen3-8b", delay_seconds=0.002)
    runner = _runner(tmp_path, plan, backend)
    cell_ids = sorted(runner._expected_cells)
    first_cell = cell_ids[0]
    original_write = runner.state.write_cell_result
    calls = {"count": 0}

    def fail_first_result(cell_id: str, payload: Mapping[str, Any]) -> Path:
        calls["count"] += 1
        if calls["count"] == 1:
            raise RuntimeError("simulated crash after staged responses")
        return original_write(cell_id, payload)

    runner.state.write_cell_result = fail_first_result  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="simulated crash"):
        runner.run()
    assert backend.generate_batch_calls == 1
    assert runner.state.load_cell_inflight(first_cell) is None
    assert runner.state.load_cell_responses(first_cell) is not None
    assert runner.state.load_cell_result(first_cell) is None
    staged_requests = list(
        (runner.state.root / "cells" / first_cell / "requests").iterdir()
    )
    assert len(staged_requests) >= 1
    assert (
        runner.state.load_cell_request_record(first_cell, staged_requests[0].stem)
        is not None
    )

    backend_resume = FakeBenchmarkBackend("qwen3-8b", delay_seconds=0.002)
    outcome = _runner(tmp_path, plan, backend_resume).run()
    assert outcome.cells_completed_total == 2
    # The crashed cell was replayed from staged responses; only the second
    # planned cell invoked the live batch backend.
    assert backend_resume.generate_batch_calls == 1
    assert backend_resume.batch_request_sizes == [1]
    assert (
        _runner(tmp_path, plan, backend_resume).state.load_cell_responses(first_cell)
        is None
    )
    report = _consolidate(tmp_path, model_key="qwen3-8b")
    assert report["verified_completeness"]["request_count"] == 3
    assert report["metrics"]["overall"]["completed_count"] == 3


def test_ambiguous_inflight_marker_fails_closed_until_explicit_restart(
    tmp_path: Path,
) -> None:
    plan = _plan("qwen3-8b", batch_sizes=(1,), workload_tokens=(256,))
    backend = FakeBenchmarkBackend("qwen3-8b")
    runner = _runner(tmp_path, plan, backend)
    batch_size = 1
    group = plan.batch_groups(batch_size)[0]
    first_cell = cell_id_for(
        batch_size=batch_size,
        units=group,
        model_key=plan.model_key,
        generation_config_sha256=runner._generation_sha256,
        scoring_configuration_sha256=runner._scoring_configuration_sha256,
    )
    _, identities, _, keys = runner._expected_group_data(group)
    runner.state.write_cell_inflight(
        first_cell,
        {
            "cell_id": first_cell,
            "batch_size": batch_size,
            "batch_request_count": len(group),
            "backend_request_keys": keys,
            "backend_id": backend.backend_id,
            "request_identity_hashes": [identity.request_id for identity in identities],
        },
    )
    failing_runner = _runner(tmp_path, plan, FakeBenchmarkBackend("qwen3-8b"))
    with pytest.raises(BenchmarkAmbiguousRecoveryError):
        failing_runner.run()
    assert failing_runner.state.load_cell_result(first_cell) is None
    assert failing_runner.state.load_cell_inflight(first_cell) is not None

    restart_backend = FakeBenchmarkBackend("qwen3-8b")
    restart_runner = _runner(
        tmp_path, plan, restart_backend, allow_ambiguous_restart=True
    )
    outcome = restart_runner.run()
    assert outcome.ambiguous_restarts_this_invocation == 1
    assert outcome.cells_completed_total == 3
    archived = restart_runner.state.load_archived_inflights(first_cell)
    assert len(archived) == 1
    assert archived[0]["cell_id"] == first_cell
    report = _consolidate(tmp_path, model_key="qwen3-8b")
    assert report["metrics"]["overall"]["completed_count"] == 3


def test_backend_exception_retains_inflight_marker_and_is_sanitized(
    tmp_path: Path,
) -> None:
    plan = _plan("qwen3-8b", batch_sizes=(1,), workload_tokens=(256,))
    backend = FakeBenchmarkBackend(
        "qwen3-8b", raise_batch=True, raise_message="SECRET backend token xyz"
    )
    runner = _runner(tmp_path, plan, backend)
    first_group = plan.batch_groups(1)[0]
    first_cell = cell_id_for(
        batch_size=1,
        units=first_group,
        model_key=plan.model_key,
        generation_config_sha256=runner._generation_sha256,
        scoring_configuration_sha256=runner._scoring_configuration_sha256,
    )
    with pytest.raises(BenchmarkBackendInvocationError) as caught:
        runner.run()
    assert caught.value.code == "batch_backend_exception"
    assert caught.value.exception_type == "RuntimeError"
    assert "SECRET" not in str(caught.value)
    assert "xyz" not in str(caught.value)
    assert runner.state.load_cell_inflight(first_cell) is not None
    assert runner.state.load_cell_responses(first_cell) is None
    assert runner.state.load_cell_result(first_cell) is None

    resume_backend = FakeBenchmarkBackend("qwen3-8b")
    resume_runner = _runner(
        tmp_path, plan, resume_backend, allow_ambiguous_restart=True
    )
    outcome = resume_runner.run()
    assert outcome.ambiguous_restarts_this_invocation == 1
    assert outcome.cells_completed_total == 3
    assert (
        _consolidate(tmp_path, model_key="qwen3-8b")["verified_completeness"][
            "completed_cells"
        ]
        == 3
    )


def test_held_out_execution_lock_quality_metric_guard_and_plan_limits(
    tmp_path: Path,
) -> None:
    assert assert_held_out_execution_disabled() is False
    protocol = load_protocol()
    assert protocol["held_out_execution_authorized"] is False
    bad_protocol = dict(protocol)
    bad_protocol["held_out_execution_authorized"] = True
    bad_path = tmp_path / "protocol_held_out_enabled.json"
    bad_path.write_text(json.dumps(bad_protocol), encoding="utf-8")
    with pytest.raises(HeldOutExecutionLockedError):
        assert_held_out_execution_disabled(bad_path)
    plan = _plan("qwen3-8b")
    with pytest.raises(HeldOutExecutionLockedError):
        _runner(
            tmp_path,
            plan,
            FakeBenchmarkBackend("qwen3-8b"),
            protocol_path=bad_path,
        )
    with pytest.raises(HeldOutExecutionLockedError):
        consolidate_benchmark(
            private_root=tmp_path / "private",
            run_id="test-run",
            model_key="qwen3-8b",
            execution_mode="replica",
            protocol_path=bad_path,
        )

    with pytest.raises(SyntheticOnlyViolation):
        assert_no_quality_metrics_in_report({"qwk": 0.42})
    with pytest.raises(SyntheticOnlyViolation):
        assert_no_quality_metrics_in_report(
            {"nested": [{"metrics": {"Accuracy": 0.9}}]}
        )
    assert_no_quality_metrics_in_report({"counts": {"success": 3}})

    with pytest.raises(BenchmarkPlanError):
        _plan("qwen3-8b", batch_sizes=(3,))
    with pytest.raises(BenchmarkPlanError):
        _plan("qwen3-8b", workload_tokens=(100,))
    with pytest.raises(BenchmarkPlanError):
        _plan("qwen3-8b", repeats=0)
    with pytest.raises(BenchmarkPlanError):
        _plan("qwen3-8b", repeats=6)
    with pytest.raises(BenchmarkPlanError):
        _plan("qwen3-8b", worker_count=2, worker_index=2)
    with pytest.raises(BenchmarkPlanError):
        BenchmarkPlan(
            model_key="qwen3-8b",
            max_new_tokens=512,
            seed=APPROVED_SEED,
        )
    with pytest.raises(BenchmarkPlanError):
        BenchmarkPlan(
            model_key="qwen3-8b",
            max_new_tokens=APPROVED_MAX_NEW_TOKENS,
            seed=7,
        )
    with pytest.raises(BenchmarkPlanError):
        BenchmarkPlan(
            model_key="qwen3-8b",
            conditions=("full", "names"),
        )
    with pytest.raises(BenchmarkPlanError):
        BenchmarkPlan(
            model_key="qwen3-8b",
            execution_mode="shard",
            worker_index=1,
            worker_count=2,
        )
    assert ALLOWED_BATCH_SIZES == (1, 2, 4, 8)

    partition_plan = _plan("qwen3-8b", worker_count=2)
    other_partition_plan = _plan("qwen3-8b", worker_index=1, worker_count=2)
    units = partition_plan.all_units()
    complete = verify_partition_completeness(
        {
            0: partition_plan.assigned_units(),
            1: other_partition_plan.assigned_units(),
        },
        worker_count=2,
        expected_units=units,
    )
    assert complete["complete"] is True and complete["disjoint"] is True
    with pytest.raises(BenchmarkPlanError):
        verify_partition_completeness(
            {0: units[:2], 1: units[:2]},
            worker_count=2,
            expected_units=units,
        )
    with pytest.raises(BenchmarkPlanError):
        verify_partition_completeness(
            {0: units},
            worker_count=2,
            expected_units=units,
        )


def test_pending_feasibility_report_is_clearly_labelled_and_safe(
    tmp_path: Path,
) -> None:
    pending = build_pending_feasibility_report()
    assert pending["status"] == "pending_cloud_gpu_benchmark"
    assert pending["synthetic_only"] is True
    assert pending["official_rubric_used"] is False
    assert pending["student_essays_used"] is False
    assert pending["held_out_execution_authorized"] is False
    assert pending["quality_metrics_computed"] is False
    assert pending["measured_vs_projected"]["measured"] == []
    assert pending["measured_vs_projected"]["projected"] == []
    assert [item["key"] for item in pending["models_pending"]] == list(MODEL_ORDER)
    assert pending["feasibility_table_columns"] == list(FEASIBILITY_COLUMNS)
    assert len(pending["feasibility_rows"]) == 4
    for row in pending["feasibility_rows"]:
        assert row["Peak VRAM"] == "pending cloud GPU measurement"
        assert row["Throughput"] == "pending cloud GPU measurement"
        assert row["Projected runtime"] == "pending cloud GPU measurement"
    assert "pending" in pending["reason"].lower()
    assert_public_payload_safe(pending, context="pending report")

    output_dir = tmp_path / "pending_public"
    written = write_pending_feasibility_report(output_dir=output_dir)
    assert set(written) == {"json", "markdown"}
    payload = json.loads(written["json"].read_text(encoding="utf-8"))
    assert payload["status"] == "pending_cloud_gpu_benchmark"
    markdown = written["markdown"].read_text(encoding="utf-8")
    assert "PENDING CLOUD EXECUTION" in markdown
    assert "pending cloud GPU measurement" in markdown
    with pytest.raises(PrivacyViolationError):
        write_pending_feasibility_report(output_dir=tmp_path / "private" / "pending")


def test_projection_helpers_and_metric_aggregation_edge_cases() -> None:
    metrics = aggregate_request_records([])
    assert metrics["request_count"] == 0
    assert metrics["availability"]["all_scores_available_rate"] is None
    unavailable = project_runtime(
        metrics=metrics,
        load_seconds=1.0,
        worker_count=1,
        execution_mode="replica",
    )
    assert unavailable["available"] is False
    assert unavailable["basis"] == "projected"
    record = {
        "batch_size": 1,
        "completed": True,
        "terminal_failure": False,
        "backend_call_count": 1,
        "truncated_attempt_count": 0,
        "transport_retry_count": 0,
        "regeneration_count": 0,
        "extra_backend_call_count": 0,
        "extra_generation_seconds": 0.0,
        "all_scores_available": True,
        "schema_compliant": True,
        "exact_quote_authentic": True,
        "full_response_compliant": True,
        "score_available_count": 6,
        "attempt_status_counts": {"success": 1},
        "backend_failure_code_counts": {},
        "scoring_failure_code_counts": {},
        "initial_input_tokens": 100,
        "initial_output_tokens": 50,
        "total_input_tokens": 100,
        "total_output_tokens": 50,
        "batch_generation_seconds_attributed": 2.0,
        "validation_persistence_seconds": 0.5,
        "generation_seconds": 2.0,
        "e2e_seconds": 2.5,
    }
    one = aggregate_request_records([record])
    assert one["throughput"]["output_tokens_per_second"] == pytest.approx(25.0)
    assert one["throughput"]["requests_per_second"] == pytest.approx(0.5)
    assert one["latency_seconds"]["e2e"]["median"] == pytest.approx(2.5)
    projected = project_runtime(
        metrics=one,
        load_seconds=10.0,
        worker_count=2,
        execution_mode="replica",
    )
    assert projected["available"] is True
    first = projected["projections"][0]
    assert first["essay_count"] == 100
    assert first["base_requests"] == 300
    assert first["repeated_run_requests"] == 300
    assert first["total_requests"] == 600
    assert first["loading_seconds"] == pytest.approx(10.0)
    assert first["generation_seconds"] == pytest.approx(600 * 2.0 / 2)
    assert first["checkpoint_validation_persistence_seconds"] == pytest.approx(
        600 * 0.5 / 2
    )
    shard_projection = project_runtime(
        metrics=one,
        load_seconds=10.0,
        worker_count=1,
        execution_mode="shard",
    )
    assert shard_projection["projections"][0]["generation_seconds"] == pytest.approx(
        600 * 2.0
    )
    negative = project_runtime(
        metrics=one,
        load_seconds=-1.0,
        worker_count=1,
        execution_mode="replica",
    )
    assert negative["available"] is False
    with pytest.raises(ValueError):
        project_runtime(
            metrics=one,
            load_seconds=1.0,
            worker_count=0,
            execution_mode="replica",
        )


def test_cli_scripts_help_model_registry_and_pending_template() -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    for script_name in (
        "run_model_benchmark.py",
        "run_replica_benchmark.py",
        "consolidate_benchmark.py",
        "check_model_checkpoints.py",
    ):
        completed = subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / script_name), "--help"],
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert completed.returncode == 0, completed.stderr
        assert "usage:" in completed.stdout.lower()

    registry = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "check_model_checkpoints.py"),
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert registry.returncode == 0, registry.stderr
    registry_payload = json.loads(registry.stdout)
    assert registry_payload["all_checks_passed"] is True
    assert registry_payload["protocol_held_out_execution_authorized"] is False
    assert registry_payload["checks"]["four_planned_models"] is True
    assert registry_payload["checks"]["protocol_held_out_execution_disabled"] is True
    assert_public_payload_safe(registry_payload, context="registry check")


def test_notebooks_and_gpu_requirements_are_prepared_without_execution() -> None:
    for kind, expected_gpus in (("kaggle", 2), ("colab", 1)):
        notebook_path = REPO_ROOT / "notebooks" / f"{kind}_model_benchmark.ipynb"
        notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
        assert notebook["nbformat"] == 4
        assert notebook["metadata"]["t04_benchmark_kind"] == kind
        assert notebook["metadata"]["kaggle"]["expectedGpuCount"] == expected_gpus
        code_cells = [
            cell for cell in notebook["cells"] if cell["cell_type"] == "code"
        ]
        assert all(cell["outputs"] == [] for cell in code_cells)
        assert all(cell["execution_count"] is None for cell in code_cells)
        combined = "\n".join(
            "".join(cell["source"]) for cell in notebook["cells"]
        )
        for required in (
            "held_out_execution_authorized",
            "install_gpu_stack.sh",
            "verify_gpu_environment.py",
            "check_model_checkpoints.py",
            "prefetch_model.py",
            "run_model_benchmark.py",
            "consolidate_benchmark.py",
            "HF_TOKEN",
            "PRIVATE_ROOT",
        ):
            assert required in combined, f"{kind} notebook missing {required}"
        assert "student essays" in combined.lower()
        assert "quality metrics" in combined.lower()
        assert "qwk" in combined.lower()
    requirements = (REPO_ROOT / "requirements-gpu.txt").read_text(encoding="utf-8")
    for pin in (
        "torch==2.9.1",
        "transformers==4.57.6",
        "accelerate==1.12.0",
        "bitsandbytes==0.48.2",
        "sentencepiece==0.2.1",
        "protobuf==6.32.1",
        "huggingface-hub==0.36.0",
        "safetensors==0.6.2",
        "tokenizers==0.22.1",
    ):
        assert pin in requirements
    install_script = (REPO_ROOT / "scripts" / "cloud" / "install_gpu_stack.sh").read_text()
    assert "AES_ALLOW_CLOUD_GPU_INSTALL" in install_script
    assert "download.pytorch.org/whl/cu126" in install_script
    prefetch_script = (REPO_ROOT / "scripts" / "cloud" / "prefetch_model.py").read_text()
    assert "AES_ALLOW_CLOUD_GPU_INSTALL" in prefetch_script
    assert "snapshot_download" in prefetch_script

def test_cloud_scripts_refuse_local_execution_and_verify_flag_is_removed(
    tmp_path: Path,
) -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    env.pop("AES_ALLOW_CLOUD_GPU_INSTALL", None)

    verify_help = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "cloud" / "verify_gpu_environment.py"),
            "--help",
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert verify_help.returncode == 0
    assert "usage:" in verify_help.stdout.lower()
    assert "--allow-cpu" not in verify_help.stdout

    install = subprocess.run(
        ["bash", str(REPO_ROOT / "scripts" / "cloud" / "install_gpu_stack.sh")],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert install.returncode == 2
    assert "refusing" in (install.stdout + install.stderr).lower()

    prefetch_target = tmp_path / "must_not_be_created"
    prefetch = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "cloud" / "prefetch_model.py"),
            "--model",
            "qwen3-14b",
            "--cache-dir",
            str(prefetch_target),
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert prefetch.returncode == 2
    assert json.loads(prefetch.stderr)["status"] == "refused"
    assert not prefetch_target.exists()
