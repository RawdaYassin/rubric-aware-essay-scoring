"""Benchmark plan guardrails, deterministic partitioning and held-out lock.

T04 benchmarking is synthetic-only. The held-out execution flag in the
preserved initial protocol must remain false; the benchmark runner also refuses
to accept any non-synthetic rubric/dataset context or any held-out option.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from aes.backends.base import GenerationConfig, ModelIdentity
from aes.backends.hf_models import get_model_spec
from aes.config import load_protocol
from aes.rubrics.conditions import CONDITIONS, OFFICIAL_CANONICAL_RUBRIC_SHA256
from aes.benchmark.synthetic import (
    SYNTHETIC_DATASET_VERSION,
    SYNTHETIC_WORKLOAD_TOKEN_TARGETS,
    SyntheticBenchmarkContext,
)

ALLOWED_BATCH_SIZES: tuple[int, ...] = (1, 2, 4, 8)
APPROVED_MAX_NEW_TOKENS = 1024
APPROVED_SEED = 42
MAX_REPEATS = 5

WorkUnit = tuple[int, str, int]  # (target_tokens, condition, repeat)


class BenchmarkPlanError(ValueError):
    """Invalid benchmark plan or incompatible model/mode selection."""


class SyntheticOnlyViolation(RuntimeError):
    """Attempt to run T04 benchmarking with non-synthetic or held-out data."""


class HeldOutExecutionLockedError(SyntheticOnlyViolation):
    """Held-out execution is not authorized for T04."""


def assert_held_out_execution_disabled(
    protocol_path: str | Path | None = None,
) -> bool:
    """Fail closed unless the initial protocol keeps held-out disabled."""
    protocol: Mapping[str, Any] = load_protocol(protocol_path)
    authorized = protocol.get("held_out_execution_authorized")
    if authorized is not False:
        raise HeldOutExecutionLockedError(
            "T04 benchmark runner refuses execution because "
            "held_out_execution_authorized is not false in the protocol config"
        )
    return False


def assert_synthetic_only(context: SyntheticBenchmarkContext) -> None:
    """Reject contexts using the official rubric or a non-synthetic dataset."""
    if not isinstance(context, SyntheticBenchmarkContext):
        raise SyntheticOnlyViolation(
            "T04 benchmark runner accepts only SyntheticBenchmarkContext"
        )
    if context.configuration.canonical_rubric_sha256 == OFFICIAL_CANONICAL_RUBRIC_SHA256:
        raise SyntheticOnlyViolation(
            "T04 benchmark runner refuses the official rubric; synthetic "
            "placeholder rubric only"
        )
    request = context.request(
        target_tokens=next(iter(sorted(context.workloads))),
        condition="full",
        repeat=1,
        model=ModelIdentity("synthetic/guard", "synthetic-revision"),
        generation=GenerationConfig(),
    )
    if request.dataset_version != SYNTHETIC_DATASET_VERSION:
        raise SyntheticOnlyViolation(
            "T04 benchmark runner refuses non-synthetic dataset versions"
        )


def assert_no_quality_metrics_in_report(payload: Mapping[str, Any]) -> None:
    """Defensive check: synthetic benchmark reports never contain QWK metrics."""
    forbidden = {
        "qwk",
        "quadratic_weighted_kappa",
        "weighted_kappa",
        "mae",
        "mean_absolute_error",
        "accuracy",
        "human_score_correlation",
    }
    stack: list[Any] = [payload]
    while stack:
        item = stack.pop()
        if isinstance(item, Mapping):
            for key, value in item.items():
                if str(key).casefold() in forbidden:
                    raise SyntheticOnlyViolation(
                        f"Synthetic benchmark report must not contain quality metric {key!r}"
                    )
                stack.append(value)
        elif isinstance(item, (list, tuple)):
            stack.extend(item)


@dataclass(frozen=True)
class BenchmarkPlan:
    """Immutable benchmark dimensions and deterministic worker partition."""

    model_key: str
    execution_mode: str = "replica"
    batch_sizes: tuple[int, ...] = ALLOWED_BATCH_SIZES
    workload_tokens: tuple[int, ...] = SYNTHETIC_WORKLOAD_TOKEN_TARGETS
    conditions: tuple[str, ...] = CONDITIONS
    repeats: int = 1
    max_new_tokens: int = APPROVED_MAX_NEW_TOKENS
    seed: int = APPROVED_SEED
    worker_index: int = 0
    worker_count: int = 1

    def __post_init__(self) -> None:
        spec = get_model_spec(self.model_key)
        object.__setattr__(self, "model_key", spec.key)
        if self.execution_mode not in {"replica", "shard"}:
            raise BenchmarkPlanError("execution_mode must be 'replica' or 'shard'")
        if spec.min_gpus > 1 and self.execution_mode != "shard":
            raise BenchmarkPlanError(
                f"{spec.key} requires {spec.min_gpus} GPUs and must use shard mode"
            )
        for label, values, allowed in (
            ("batch_sizes", self.batch_sizes, ALLOWED_BATCH_SIZES),
            (
                "workload_tokens",
                self.workload_tokens,
                SYNTHETIC_WORKLOAD_TOKEN_TARGETS,
            ),
        ):
            if (
                not isinstance(values, tuple)
                or not values
                or any(
                    isinstance(value, bool) or not isinstance(value, int)
                    for value in values
                )
            ):
                raise BenchmarkPlanError(f"{label} must be a nonempty tuple of integers")
            if len(set(values)) != len(values):
                raise BenchmarkPlanError(f"{label} must not contain duplicates")
            if any(value not in allowed for value in values):
                raise BenchmarkPlanError(
                    f"{label} must be a subset of {list(allowed)}; got {list(values)}"
                )
        if not isinstance(self.conditions, tuple) or self.conditions != CONDITIONS:
            raise BenchmarkPlanError(
                f"conditions must be exactly the three experimental conditions {CONDITIONS}"
            )
        if (
            isinstance(self.repeats, bool)
            or not isinstance(self.repeats, int)
            or not (1 <= self.repeats <= MAX_REPEATS)
        ):
            raise BenchmarkPlanError(f"repeats must be an integer in 1..{MAX_REPEATS}")
        if (
            isinstance(self.max_new_tokens, bool)
            or not isinstance(self.max_new_tokens, int)
            or self.max_new_tokens != APPROVED_MAX_NEW_TOKENS
        ):
            raise BenchmarkPlanError(
                f"max_new_tokens must equal the approved {APPROVED_MAX_NEW_TOKENS}-token cap; "
                "the cap is not varied across benchmark cells or models"
            )
        if (
            isinstance(self.seed, bool)
            or not isinstance(self.seed, int)
            or self.seed != APPROVED_SEED
        ):
            raise BenchmarkPlanError(
                f"seed must equal the approved {APPROVED_SEED} generation seed"
            )
        if (
            isinstance(self.worker_count, bool)
            or not isinstance(self.worker_count, int)
            or self.worker_count < 1
        ):
            raise BenchmarkPlanError("worker_count must be a positive integer")
        if (
            isinstance(self.worker_index, bool)
            or not isinstance(self.worker_index, int)
            or not (0 <= self.worker_index < self.worker_count)
        ):
            raise BenchmarkPlanError(
                "worker_index must satisfy 0 <= worker_index < worker_count"
            )
        if self.execution_mode == "shard" and self.worker_count != 1:
            raise BenchmarkPlanError(
                "shard execution uses one coordinated worker across both GPUs; "
                "worker_count must be 1"
            )

    @property
    def canonical_dimensions(self) -> dict[str, Any]:
        return {
            "model_key": self.model_key,
            "execution_mode": self.execution_mode,
            "batch_sizes": list(self.batch_sizes),
            "workload_tokens": list(self.workload_tokens),
            "conditions": list(self.conditions),
            "repeats": self.repeats,
            "max_new_tokens": self.max_new_tokens,
            "seed": self.seed,
            "worker_count": self.worker_count,
        }

    def all_units(self) -> tuple[WorkUnit, ...]:
        """Return all deterministic (target, condition, repeat) work units."""
        workload_order = tuple(sorted(self.workload_tokens))
        return tuple(
            (target, condition, repeat)
            for target in workload_order
            for repeat in range(1, self.repeats + 1)
            for condition in self.conditions
        )

    def partition_sizes(self) -> tuple[int, ...]:
        total = len(self.all_units())
        return tuple(
            sum(1 for index in range(total) if index % self.worker_count == worker)
            for worker in range(self.worker_count)
        )

    def assigned_units(self) -> tuple[WorkUnit, ...]:
        """Disjoint round-robin worker partition covering all work units."""
        return tuple(
            unit
            for index, unit in enumerate(self.all_units())
            if index % self.worker_count == self.worker_index
        )

    def batch_groups(self, batch_size: int) -> tuple[tuple[WorkUnit, ...], ...]:
        if batch_size not in self.batch_sizes:
            raise BenchmarkPlanError(
                f"batch_size {batch_size} was not requested in the plan"
            )
        units = self.assigned_units()
        return tuple(
            units[start : start + batch_size]
            for start in range(0, len(units), batch_size)
        )


def verify_partition_completeness(
    worker_units: Mapping[int, Sequence[WorkUnit]],
    *,
    worker_count: int,
    expected_units: Sequence[WorkUnit],
) -> dict[str, Any]:
    """Verify worker assignments are disjoint and cover every work unit."""
    if set(worker_units) != set(range(worker_count)):
        raise BenchmarkPlanError(
            "Worker manifests do not cover every worker index exactly once"
        )
    seen: list[WorkUnit] = []
    counts: dict[str, int] = {}
    for worker_index in range(worker_count):
        units = tuple(worker_units[worker_index])
        if len(set(units)) != len(units):
            raise BenchmarkPlanError(
                f"Worker {worker_index} contains duplicate assigned work units"
            )
        counts[str(worker_index)] = len(units)
        seen.extend(units)
    if len(set(seen)) != len(seen):
        raise BenchmarkPlanError("Worker assignments overlap across worker stores")
    if set(seen) != set(tuple(unit) for unit in expected_units):
        missing = sorted(set(expected_units) - set(seen))
        extra = sorted(set(seen) - set(expected_units))
        raise BenchmarkPlanError(
            "Worker assignments do not partition the planned units "
            f"(missing={missing}, extra={extra})"
        )
    return {
        "worker_count": worker_count,
        "worker_unit_counts": counts,
        "total_units": len(seen),
        "disjoint": True,
        "complete": True,
    }


def cell_id_for(
    *,
    batch_size: int,
    units: Sequence[WorkUnit],
    model_key: str,
    generation_config_sha256: str,
    scoring_configuration_sha256: str,
) -> str:
    """Deterministic cell ID binding batch composition and runtime configs."""
    from aes.canonical_json import canonical_json_sha256

    return canonical_json_sha256(
        {
            "schema_version": "aes.benchmark_cell_identity.v1",
            "model_key": model_key,
            "batch_size": int(batch_size),
            "units": [
                {
                    "target_tokens": int(target),
                    "condition": condition,
                    "repeat": int(repeat),
                }
                for target, condition, repeat in units
            ],
            "generation_config_sha256": generation_config_sha256,
            "scoring_configuration_sha256": scoring_configuration_sha256,
        }
    )


def expected_worker_cells(
    plan: BenchmarkPlan,
    *,
    generation_config_sha256: str,
    scoring_configuration_sha256: str,
) -> dict[str, tuple[int, tuple[WorkUnit, ...]]]:
    """Map deterministic cell IDs to (batch_size, units) for this worker."""
    expected: dict[str, tuple[int, tuple[WorkUnit, ...]]] = {}
    for batch_size in sorted(plan.batch_sizes):
        for group in plan.batch_groups(batch_size):
            for unit_tuple in (group,):
                cell_id = cell_id_for(
                    batch_size=batch_size,
                    units=unit_tuple,
                    model_key=plan.model_key,
                    generation_config_sha256=generation_config_sha256,
                    scoring_configuration_sha256=scoring_configuration_sha256,
                )
                expected[cell_id] = (batch_size, unit_tuple)
    return expected
