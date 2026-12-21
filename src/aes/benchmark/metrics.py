"""Aggregate benchmark metrics, memory summaries and runtime projections.

No metric in this module uses human ratings, QWK, MAE or accuracy. Latencies,
token counts, throughput, availability/compliance rates, retry/truncation/
failure rates and runtime projections are computed only from synthetic
benchmark records.
"""

from __future__ import annotations

import math
import statistics
from typing import Any, Iterable, Mapping, Sequence

ESSAY_PROJECTION_COUNTS: tuple[int, ...] = (100, 200, 300, 500, 1000)


def percentile(values: Sequence[float], q: float) -> float | None:
    """Linear-interpolated percentile (q in [0, 1]); None for empty input."""
    if not isinstance(q, (int, float)) or isinstance(q, bool) or not (0 <= q <= 1):
        raise ValueError("q must be in [0, 1]")
    cleaned = sorted(float(value) for value in values if value is not None)
    if not cleaned:
        return None
    if len(cleaned) == 1:
        return cleaned[0]
    position = (len(cleaned) - 1) * float(q)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return cleaned[lower]
    fraction = position - lower
    return cleaned[lower] + fraction * (cleaned[upper] - cleaned[lower])


def summarize_latency(values: Iterable[float]) -> dict[str, Any]:
    cleaned = [float(value) for value in values if value is not None]
    if not cleaned:
        return {
            "count": 0,
            "median": None,
            "p90": None,
            "mean": None,
            "min": None,
            "max": None,
        }
    return {
        "count": len(cleaned),
        "median": statistics.median(cleaned),
        "p90": percentile(cleaned, 0.90),
        "mean": statistics.fmean(cleaned),
        "min": min(cleaned),
        "max": max(cleaned),
    }


def normalize_memory_snapshot(
    snapshot: Mapping[str, Any] | None,
) -> dict[str, dict[str, int]]:
    """Normalize PyTorch allocator snapshots to allocated/reserved peaks."""
    if not snapshot or not isinstance(snapshot, Mapping):
        return {}
    normalized: dict[str, dict[str, int]] = {}
    for gpu, stats in snapshot.items():
        if not isinstance(stats, Mapping):
            continue
        allocated = stats.get(
            "max_allocated_bytes",
            stats.get("allocated_bytes", stats.get("memory_allocated")),
        )
        reserved = stats.get(
            "max_reserved_bytes",
            stats.get("reserved_bytes", stats.get("memory_reserved")),
        )
        if allocated is None and reserved is None:
            continue

        def _nonnegative(value: Any) -> int:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return 0
            if not math.isfinite(value) or value < 0:
                return 0
            return int(value)

        normalized[str(gpu)] = {
            "max_allocated_bytes": _nonnegative(allocated),
            "max_reserved_bytes": _nonnegative(reserved),
        }
    return normalized


def merge_memory_peaks(
    *snapshots: Mapping[str, Any] | None,
) -> dict[str, dict[str, int]]:
    """Return per-GPU elementwise maxima across normalized/raw snapshots."""
    merged: dict[str, dict[str, int]] = {}
    for snapshot in snapshots:
        for gpu, stats in normalize_memory_snapshot(snapshot).items():
            current = merged.setdefault(
                gpu, {"max_allocated_bytes": 0, "max_reserved_bytes": 0}
            )
            current["max_allocated_bytes"] = max(
                current["max_allocated_bytes"], stats["max_allocated_bytes"]
            )
            current["max_reserved_bytes"] = max(
                current["max_reserved_bytes"], stats["max_reserved_bytes"]
            )
    return merged


def memory_peak_summary(
    snapshot: Mapping[str, Any] | None,
) -> dict[str, Any]:
    normalized = normalize_memory_snapshot(snapshot)
    total_allocated = sum(
        stats["max_allocated_bytes"] for stats in normalized.values()
    )
    total_reserved = sum(
        stats["max_reserved_bytes"] for stats in normalized.values()
    )
    return {
        "by_gpu": {
            gpu: {
                **stats,
                "max_allocated_gib": stats["max_allocated_bytes"] / (1024**3),
                "max_reserved_gib": stats["max_reserved_bytes"] / (1024**3),
            }
            for gpu, stats in sorted(normalized.items())
        },
        "total_max_allocated_bytes": total_allocated,
        "total_max_reserved_bytes": total_reserved,
        "total_max_allocated_gib": total_allocated / (1024**3),
        "total_max_reserved_gib": total_reserved / (1024**3),
        "available": bool(normalized),
        "measurement_note": (
            "PyTorch CUDA allocator peak tensor memory from load and inference; "
            "does not include every CUDA context/driver allocation"
        ),
    }


def _rate(numerator: int, denominator: int) -> float | None:
    return (numerator / denominator) if denominator > 0 else None


def aggregate_request_records(
    records: Sequence[Mapping[str, Any]],
    *,
    batch_size: int | None = None,
) -> dict[str, Any]:
    """Aggregate per-request benchmark records into privacy-safe metrics."""
    selected = [
        record
        for record in records
        if batch_size is None or int(record.get("batch_size", -1)) == batch_size
    ]
    count = len(selected)
    completed = sum(1 for record in selected if bool(record.get("completed")))
    failed = sum(1 for record in selected if bool(record.get("terminal_failure")))
    attempt_count = sum(int(record.get("backend_call_count", 0)) for record in selected)
    truncated_attempts = sum(
        int(record.get("truncated_attempt_count", 0)) for record in selected
    )
    requests_with_truncation = sum(
        1 for record in selected if int(record.get("truncated_attempt_count", 0)) > 0
    )
    transport_retry_count = sum(
        int(record.get("transport_retry_count", 0)) for record in selected
    )
    regeneration_count = sum(
        int(record.get("regeneration_count", 0)) for record in selected
    )
    requests_with_transport_retry = sum(
        1 for record in selected if int(record.get("transport_retry_count", 0)) > 0
    )
    requests_with_regeneration = sum(
        1 for record in selected if int(record.get("regeneration_count", 0)) > 0
    )
    requests_with_any_retry = sum(
        1
        for record in selected
        if int(record.get("transport_retry_count", 0)) > 0
        or int(record.get("regeneration_count", 0)) > 0
    )
    extra_backend_call_count = sum(
        int(record.get("extra_backend_call_count", 0)) for record in selected
    )
    extra_generation_seconds_total = sum(
        float(record.get("extra_generation_seconds", 0.0)) for record in selected
    )
    scores_available = sum(
        1 for record in selected if bool(record.get("all_scores_available"))
    )
    schema_compliant = sum(
        1 for record in selected if bool(record.get("schema_compliant"))
    )
    exact_quotes = sum(
        1 for record in selected if bool(record.get("exact_quote_authentic"))
    )
    fully_compliant = sum(
        1 for record in selected if bool(record.get("full_response_compliant"))
    )
    score_criteria_available = sum(
        int(record.get("score_available_count", 0)) for record in selected
    )

    attempt_status_counts: dict[str, int] = {}
    backend_failure_code_counts: dict[str, int] = {}
    scoring_failure_code_counts: dict[str, int] = {}
    for record in selected:
        for code, value in (record.get("attempt_status_counts") or {}).items():
            attempt_status_counts[str(code)] = (
                attempt_status_counts.get(str(code), 0) + int(value)
            )
        for code, value in (record.get("backend_failure_code_counts") or {}).items():
            backend_failure_code_counts[str(code)] = (
                backend_failure_code_counts.get(str(code), 0) + int(value)
            )
        for code, value in (record.get("scoring_failure_code_counts") or {}).items():
            scoring_failure_code_counts[str(code)] = (
                scoring_failure_code_counts.get(str(code), 0) + int(value)
            )
    failed_attempts = attempt_count - attempt_status_counts.get("success", 0)
    if attempt_count == 0:
        failed_attempts = 0

    initial_input_tokens = sum(
        int(record.get("initial_input_tokens") or 0) for record in selected
    )
    initial_output_tokens = sum(
        int(record.get("initial_output_tokens") or 0) for record in selected
    )
    initial_token_measurement_requests = sum(
        1
        for record in selected
        if record.get("initial_input_tokens") is not None
        and record.get("initial_output_tokens") is not None
    )
    total_input_tokens = sum(
        int(record.get("total_input_tokens") or 0) for record in selected
    )
    total_output_tokens = sum(
        int(record.get("total_output_tokens") or 0) for record in selected
    )
    total_batch_seconds = sum(
        float(record.get("batch_generation_seconds_attributed", 0.0))
        for record in selected
    )
    total_validation_seconds = sum(
        float(record.get("validation_persistence_seconds", 0.0))
        for record in selected
    )
    total_e2e_seconds = sum(
        float(record.get("e2e_seconds", 0.0)) for record in selected
    )
    output_tokens_per_second = (
        initial_output_tokens / total_batch_seconds
        if total_batch_seconds > 0 and initial_token_measurement_requests > 0
        else None
    )
    requests_per_second = (
        count / total_batch_seconds if total_batch_seconds > 0 and count > 0 else None
    )

    return {
        "request_count": count,
        "completed_count": completed,
        "failed_count": failed,
        "attempt_count": attempt_count,
        "attempt_status_counts": dict(sorted(attempt_status_counts.items())),
        "backend_failure_code_counts": dict(sorted(backend_failure_code_counts.items())),
        "scoring_failure_code_counts": dict(sorted(scoring_failure_code_counts.items())),
        "transport_retry_count": transport_retry_count,
        "regeneration_count": regeneration_count,
        "extra_backend_call_count": extra_backend_call_count,
        "truncated_attempt_count": truncated_attempts,
        "requests_with_truncation": requests_with_truncation,
        "requests_with_transport_retry": requests_with_transport_retry,
        "requests_with_regeneration": requests_with_regeneration,
        "requests_with_any_retry": requests_with_any_retry,
        "availability": {
            "all_scores_available_count": scores_available,
            "all_scores_available_rate": _rate(scores_available, count),
            "schema_compliant_count": schema_compliant,
            "schema_compliance_rate": _rate(schema_compliant, count),
            "exact_quote_authentic_count": exact_quotes,
            "exact_quote_authenticity_rate": _rate(exact_quotes, count),
            "full_response_compliant_count": fully_compliant,
            "full_response_compliance_rate": _rate(fully_compliant, count),
            "score_available_criteria_total": score_criteria_available,
            "score_available_criteria_possible": 6 * count,
        },
        "rates": {
            "failure_rate": _rate(failed, count),
            "backend_failed_attempt_rate": _rate(failed_attempts, attempt_count),
            "truncation_attempt_rate": _rate(truncated_attempts, attempt_count),
            "truncation_request_rate": _rate(requests_with_truncation, count),
            "transport_retries_per_request": _rate(transport_retry_count, count),
            "regenerations_per_request": _rate(regeneration_count, count),
            "requests_with_transport_retry_rate": _rate(
                requests_with_transport_retry, count
            ),
            "requests_with_regeneration_rate": _rate(
                requests_with_regeneration, count
            ),
            "requests_with_any_retry_rate": _rate(requests_with_any_retry, count),
        },
        "token_usage": {
            "initial_input_tokens_sum": initial_input_tokens,
            "initial_output_tokens_sum": initial_output_tokens,
            "initial_token_measurement_requests": initial_token_measurement_requests,
            "all_attempts_input_tokens_sum": total_input_tokens,
            "all_attempts_output_tokens_sum": total_output_tokens,
        },
        "throughput": {
            "output_tokens_per_second": output_tokens_per_second,
            "requests_per_second": requests_per_second,
            "total_batch_generation_seconds": total_batch_seconds,
            "total_extra_generation_seconds": extra_generation_seconds_total,
            "basis": "initial measured batch generation over summed attributed batch seconds",
        },
        "latency_seconds": {
            "e2e": summarize_latency(
                record.get("e2e_seconds", 0.0) for record in selected
            ),
            "generation": summarize_latency(
                record.get("generation_seconds", 0.0) for record in selected
            ),
            "batch_attributed_generation": summarize_latency(
                record.get("batch_generation_seconds_attributed", 0.0)
                for record in selected
            ),
            "extra_generation": summarize_latency(
                record.get("extra_generation_seconds", 0.0) for record in selected
            ),
            "validation_persistence": summarize_latency(
                record.get("validation_persistence_seconds", 0.0)
                for record in selected
            ),
        },
        "timing_totals": {
            "batch_generation_seconds": total_batch_seconds,
            "extra_generation_seconds": extra_generation_seconds_total,
            "validation_persistence_seconds": total_validation_seconds,
            "e2e_seconds_sum": total_e2e_seconds,
        },
    }


def project_runtime(
    *,
    metrics: Mapping[str, Any],
    load_seconds: float | None,
    worker_count: int,
    execution_mode: str,
    essay_counts: Sequence[int] = ESSAY_PROJECTION_COUNTS,
    repeats_total_runs: int = 3,
    repeat_subset_n: int = 50,
    condition_count: int = 3,
) -> dict[str, Any]:
    """Project wall-clock runtimes from measured synthetic benchmark inputs.

    The projection explicitly accounts for loading, all three experimental
    conditions, repeated runs on the protocol repeat subset, measured transport
    retry/regeneration rates, and per-request validation/checkpoint overhead.
    All fields are marked ``projected``; they are not measured end-to-end
    experiment durations.
    """
    if not isinstance(metrics, Mapping) or int(metrics.get("request_count", 0)) <= 0:
        return {
            "available": False,
            "reason": "no measured synthetic benchmark requests",
            "basis": "projected",
            "essay_counts": list(essay_counts),
        }
    if load_seconds is None or not math.isfinite(load_seconds) or load_seconds < 0:
        return {
            "available": False,
            "reason": "measured model loading time is unavailable",
            "basis": "projected",
            "essay_counts": list(essay_counts),
        }
    if worker_count < 1:
        raise ValueError("worker_count must be positive")
    parallel_workers = worker_count if execution_mode == "replica" else 1
    latency = metrics["latency_seconds"]
    base_generation = latency["batch_attributed_generation"]["median"]
    validation_persistence = latency["validation_persistence"]["median"]
    if base_generation is None or validation_persistence is None:
        return {
            "available": False,
            "reason": "measured generation or validation latency unavailable",
            "basis": "projected",
            "essay_counts": list(essay_counts),
        }
    rates = metrics["rates"]
    transport_retries_per_request = float(rates.get("transport_retries_per_request") or 0.0)
    regenerations_per_request = float(rates.get("regenerations_per_request") or 0.0)
    extra_calls = int(metrics.get("extra_backend_call_count", 0))
    extra_seconds_total = float(metrics["timing_totals"].get("extra_generation_seconds", 0.0))
    if extra_calls > 0 and extra_seconds_total > 0:
        retry_call_seconds = extra_seconds_total / extra_calls
        retry_call_basis = "measured_extra_retry_regeneration_call_average"
    else:
        retry_call_seconds = float(base_generation)
        retry_call_basis = "median_attributed_generation_proxy_no_extra_calls_observed"
    assumptions = {
        "conditions_per_essay": condition_count,
        "repeats_total_runs_on_subset": repeats_total_runs,
        "repeat_subset_n": repeat_subset_n,
        "parallel_workers_used_in_projection": parallel_workers,
        "execution_mode": execution_mode,
        "load_workers_in_parallel": execution_mode == "replica",
        "transport_retries_per_request_measured": transport_retries_per_request,
        "regenerations_per_request_measured": regenerations_per_request,
        "retry_call_seconds_basis": retry_call_basis,
        "retry_call_seconds_estimate": retry_call_seconds,
        "per_request_attributed_generation_seconds_median": base_generation,
        "per_request_validation_persistence_seconds_median": validation_persistence,
        "loading_seconds_per_worker_measured": load_seconds,
        "note": (
            "Projection assumes same throughput/latency as synthetic benchmark, "
            "parallel independent replica workers for replica mode, one batch "
            "time per request, observed retry/regeneration rates, and sequential "
            "checkpoint validation/persistence per request; it excludes human "
            "labeling, held-out collection and analysis time."
        ),
    }
    projections: list[dict[str, Any]] = []
    for essay_count in essay_counts:
        n = int(essay_count)
        base_requests = n * condition_count
        repeated_requests = max(0, repeats_total_runs - 1) * min(
            n, repeat_subset_n
        ) * condition_count
        total_requests = base_requests + repeated_requests
        expected_transport_retries = total_requests * transport_retries_per_request
        expected_regenerations = total_requests * regenerations_per_request
        extra_retry_calls = expected_transport_retries + expected_regenerations
        loading_seconds = float(load_seconds)
        generation_seconds = (
            total_requests * float(base_generation) / parallel_workers
        )
        retry_regeneration_seconds = (
            extra_retry_calls * retry_call_seconds / parallel_workers
        )
        checkpoint_validation_seconds = (
            total_requests * float(validation_persistence) / parallel_workers
        )
        total_seconds = (
            loading_seconds
            + generation_seconds
            + retry_regeneration_seconds
            + checkpoint_validation_seconds
        )
        projections.append(
            {
                "essay_count": n,
                "basis": "projected",
                "base_requests": base_requests,
                "repeated_run_requests": repeated_requests,
                "total_requests": total_requests,
                "expected_extra_retry_regeneration_calls": extra_retry_calls,
                "loading_seconds": loading_seconds,
                "loading_seconds_worker_sum": float(load_seconds) * worker_count,
                "generation_seconds": generation_seconds,
                "retry_regeneration_seconds": retry_regeneration_seconds,
                "checkpoint_validation_persistence_seconds": checkpoint_validation_seconds,
                "total_seconds": total_seconds,
                "total_minutes": total_seconds / 60.0,
                "total_hours": total_seconds / 3600.0,
            }
        )
    return {
        "available": True,
        "basis": "projected_from_measured_synthetic_benchmark",
        "essay_counts": [int(value) for value in essay_counts],
        "assumptions": assumptions,
        "projections": projections,
    }
