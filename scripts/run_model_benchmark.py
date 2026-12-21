#!/usr/bin/env python3
"""Run or resume one synthetic T04 Hugging Face GPU benchmark worker.

Cloud GPU runtime only. The script loads a verified pinned open-weight model,
runs a small synthetic smoke request through the T03 scorer, then executes or
resumes the deterministic synthetic benchmark plan using the existing backend
contract, ScoringOrchestrator, validation and private checkpoint storage.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from aes.backends.base import (
    BackendRequest,
    ExecutionStatus,
    ModelIdentity,
    messages_from_dicts,
)
from aes.backends.hf_models import get_model_spec, model_specs_public
from aes.backends.huggingface import (
    HuggingFaceLoadError,
    load_huggingface_backend,
)
from aes.benchmark.plan import (
    ALLOWED_BATCH_SIZES,
    APPROVED_MAX_NEW_TOKENS,
    APPROVED_SEED,
    BenchmarkPlan,
    BenchmarkPlanError,
)
from aes.benchmark.runner import (
    BenchmarkBackendInvocationError,
    BenchmarkRunner,
    BenchmarkRunnerError,
)
from aes.benchmark.state import BenchmarkStateError
from aes.benchmark.synthetic import (
    SYNTHETIC_WORKLOAD_TOKEN_TARGETS,
    build_synthetic_context,
)
from aes.config import get_paths
from aes.prompts.builder import build_prompt
from aes.scoring import score_response


def _parse_int_list(value: str, *, label: str, allowed: tuple[int, ...] | None = None) -> tuple[int, ...]:
    parts = [part.strip() for part in value.split(",") if part.strip()]
    if not parts:
        raise argparse.ArgumentTypeError(f"{label} must be a comma-separated list")
    parsed: list[int] = []
    for part in parts:
        try:
            number = int(part)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"{label} contains a non-integer value") from exc
        if number in parsed:
            raise argparse.ArgumentTypeError(f"{label} must not contain duplicates")
        parsed.append(number)
    if allowed is not None and any(number not in allowed for number in parsed):
        raise argparse.ArgumentTypeError(f"{label} must be a subset of {list(allowed)}")
    return tuple(parsed)


def _default_gpu_ids(mode: str) -> str:
    return "0" if mode == "replica" else "0,1"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        required=True,
        help="Model registry key, alias or exact Hugging Face model id.",
    )
    parser.add_argument(
        "--execution-mode",
        choices=("replica", "shard"),
        default=None,
        help="Replica = one visible GPU per worker; shard = one worker across two GPUs.",
    )
    parser.add_argument("--worker-index", type=int, default=0)
    parser.add_argument("--worker-count", type=int, default=1)
    parser.add_argument(
        "--run-id",
        default=None,
        help="Deterministic safe run identifier used for disjoint worker stores.",
    )
    parser.add_argument(
        "--private-root",
        type=Path,
        default=None,
        help="Private benchmark root (default: results/private/benchmark).",
    )
    parser.add_argument(
        "--protocol-config",
        type=Path,
        default=None,
        help="Preserved initial protocol JSON (must keep held-out execution disabled).",
    )
    parser.add_argument(
        "--batch-sizes",
        default=",".join(str(value) for value in ALLOWED_BATCH_SIZES),
        help="Comma-separated subset of batch sizes 1,2,4,8.",
    )
    parser.add_argument(
        "--workload-tokens",
        default=",".join(str(value) for value in SYNTHETIC_WORKLOAD_TOKEN_TARGETS),
        help="Comma-separated subset of synthetic workload targets 256,512,1024,2048.",
    )
    parser.add_argument("--repeats", type=int, default=1, help="Deterministic repeats (1..5).")
    parser.add_argument(
        "--gpu-ids",
        default=None,
        help="Visible CUDA device indices for this worker (set CUDA_VISIBLE_DEVICES first).",
    )
    parser.add_argument(
        "--max-memory-gib",
        type=float,
        default=14.0,
        help="Per-GPU load budget used for sharded device_map=auto loading.",
    )
    parser.add_argument("--cache-dir", default=None, help="HF download cache directory for this runtime.")
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Require already-cached checkpoints; useful for reproducible reruns.",
    )
    parser.add_argument(
        "--allow-ambiguous-restart",
        action="store_true",
        help="Archive an uncertain inflight benchmark batch marker and rerun that cell.",
    )
    parser.add_argument(
        "--skip-smoke",
        action="store_true",
        help="Skip the one-request synthetic smoke gate before the benchmark run.",
    )
    parser.add_argument(
        "--smoke-only",
        action="store_true",
        help="Load the model, run only the synthetic smoke gate and exit.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print machine-readable public JSON only on stdout (logs/errors on stderr).",
    )
    return parser


def _run_smoke_gate(*, backend: Any, context: Any, spec: Any) -> dict[str, Any]:
    """Run one real synthetic request through adapter + T03 parser/validator."""
    target = min(context.workloads)
    generation = backend.generation_config(
        max_new_tokens=APPROVED_MAX_NEW_TOKENS, seed=APPROVED_SEED
    )
    request = context.request(
        target_tokens=target,
        condition="full",
        repeat=1,
        model=ModelIdentity(spec.model_id, spec.revision),
        generation=generation,
        essay_id_suffix="-SMOKE",
    )
    built = build_prompt(
        essay_text=request.essay_text,
        writing_prompt=request.writing_prompt,
        condition=request.condition,
        rubric_payload=request.rubric_payload,
    )
    backend_request = BackendRequest(
        messages=tuple(messages_from_dicts(built.messages)),
        model=request.model,
        generation=generation,
    )
    response = backend.generate(backend_request)
    payload: dict[str, Any] = {
        "status": "smoke_tested",
        "synthetic_only": True,
        "model_id": spec.model_id,
        "model_revision": spec.revision,
        "workload_target_tokens": target,
        "condition": "full",
        "backend_status": response.status.value,
        "failure_code": response.failure.code if response.failure is not None else None,
        "input_tokens": response.input_tokens,
        "output_tokens": response.output_tokens,
        "finish_reason": response.finish_reason,
        "latency_seconds": response.latency_seconds,
        "passed": response.status is ExecutionStatus.SUCCESS,
    }
    if response.status is ExecutionStatus.SUCCESS and response.raw_text is not None:
        result = score_response(
            response_text=response.raw_text,
            essay_text=request.essay_text,
            condition=request.condition,
            rubric_payload=request.rubric_payload,
            configuration=request.configuration,
        )
        payload.update(
            {
                "all_scores_available": result.all_scores_available,
                "schema_compliant": result.top_level_valid and result.all_format_valid,
                "exact_quote_authentic": result.all_evidence_valid,
                "full_response_compliant": (
                    result.all_scores_available
                    and result.all_format_valid
                    and result.all_auxiliary_fields_valid
                    and result.all_evidence_valid
                ),
                "scoring_failure_codes": sorted(
                    {failure.code.value for failure in result.all_failures}
                ),
            }
        )
    return payload


def _print_json(payload: Any) -> None:
    print(json.dumps(payload, sort_keys=True, ensure_ascii=False))


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        spec = get_model_spec(args.model)
        mode = args.execution_mode or spec.default_execution_mode
        batch_sizes = _parse_int_list(
            args.batch_sizes, label="--batch-sizes", allowed=ALLOWED_BATCH_SIZES
        )
        workload_tokens = _parse_int_list(
            args.workload_tokens,
            label="--workload-tokens",
            allowed=SYNTHETIC_WORKLOAD_TOKEN_TARGETS,
        )
        plan = BenchmarkPlan(
            model_key=spec.key,
            execution_mode=mode,
            batch_sizes=batch_sizes,
            workload_tokens=workload_tokens,
            repeats=args.repeats,
            max_new_tokens=APPROVED_MAX_NEW_TOKENS,
            seed=APPROVED_SEED,
            worker_index=args.worker_index,
            worker_count=args.worker_count,
        )
        paths = get_paths()
        protocol_path = args.protocol_config or paths.protocol_config
        private_root = args.private_root or (paths.results_private / "benchmark")
        run_id = args.run_id or datetime.now(timezone.utc).strftime("t04-%Y%m%dT%H%M%SZ")
        gpu_ids = _parse_int_list(
            args.gpu_ids or _default_gpu_ids(mode), label="--gpu-ids"
        )
        hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        backend = load_huggingface_backend(
            spec,
            gpu_ids=gpu_ids,
            execution_mode=mode,
            max_memory_gib=args.max_memory_gib,
            cache_dir=args.cache_dir,
            local_files_only=bool(args.local_files_only),
            hf_token=hf_token,
        )
        context = build_synthetic_context(workload_tokens=plan.workload_tokens)
        smoke_result: dict[str, Any] | None = None
        if not args.skip_smoke:
            smoke_result = _run_smoke_gate(backend=backend, context=context, spec=spec)
            if not args.json:
                print(json.dumps({"smoke_gate": smoke_result}, sort_keys=True), file=sys.stderr)
            if not smoke_result.get("passed"):
                if args.json:
                    _print_json({"status": "smoke_failed", "smoke_gate": smoke_result})
                else:
                    print(
                        "Smoke gate failed: "
                        f"{smoke_result.get('backend_status')} {smoke_result.get('failure_code')}",
                        file=sys.stderr,
                    )
                return 2
            if args.smoke_only:
                _print_json({"status": "smoke_only_completed", "smoke_gate": smoke_result})
                return 0
        if args.smoke_only:
            parser.error("--smoke-only requires the smoke gate (remove --skip-smoke)")

        runner = BenchmarkRunner(
            plan=plan,
            backend=backend,
            private_root=private_root,
            run_id=run_id,
            context=context,
            protocol_path=protocol_path,
            allow_ambiguous_restart=bool(args.allow_ambiguous_restart),
        )
        outcome = runner.run()
        public = outcome.to_public_dict()
        if smoke_result is not None:
            public["smoke_gate"] = {
                key: smoke_result.get(key)
                for key in (
                    "passed",
                    "backend_status",
                    "all_scores_available",
                    "schema_compliant",
                    "exact_quote_authentic",
                    "full_response_compliant",
                )
            }
        if args.json:
            _print_json(public)
        else:
            print(json.dumps(public, indent=2, sort_keys=True))
        return 0
    except HuggingFaceLoadError as exc:
        print(json.dumps({"status": "model_load_failed", "code": exc.code, "message": exc.message}, sort_keys=True), file=sys.stderr)
        return 1
    except (
        BenchmarkPlanError,
        BenchmarkRunnerError,
        BenchmarkBackendInvocationError,
        BenchmarkStateError,
        OSError,
        ValueError,
        TypeError,
    ) as exc:
        print(
            json.dumps(
                {
                    "status": "benchmark_error",
                    "exception_type": type(exc).__name__,
                    "message": str(exc),
                },
                sort_keys=True,
            ),
            file=sys.stderr,
        )
        return 1
    except Exception as exc:
        # Fixed sanitized diagnostic; raw exception text is not echoed.
        print(
            json.dumps(
                {"status": "unexpected_error", "exception_type": type(exc).__name__},
                sort_keys=True,
            ),
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())
