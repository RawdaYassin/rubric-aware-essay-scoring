#!/usr/bin/env python3
"""Verify disjoint T04 worker stores and export privacy-safe feasibility aggregates."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from aes.backends.hf_models import get_model_spec
from aes.benchmark.aggregation import (
    BenchmarkConsolidationError,
    consolidate_benchmark,
    write_feasibility_exports,
    write_pending_feasibility_report,
)
from aes.benchmark.plan import SyntheticOnlyViolation
from aes.benchmark.state import BenchmarkStateError
from aes.config import get_paths
from aes.data.privacy import PrivacyViolationError


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=None, help="Registered model key or id.")
    parser.add_argument("--execution-mode", choices=("replica", "shard"), default=None)
    parser.add_argument("--run-id", default=None, help="Benchmark run identifier.")
    parser.add_argument(
        "--private-root",
        type=Path,
        default=None,
        help="Private benchmark root (default results/private/benchmark).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Public export directory (default results/benchmark/<run_id>/<model_key>).",
    )
    parser.add_argument(
        "--expected-workers",
        type=int,
        default=None,
        help="Optional strict expected worker count.",
    )
    parser.add_argument("--protocol-config", type=Path, default=None)
    parser.add_argument(
        "--pending-template",
        action="store_true",
        help="Write the clearly labelled pending (no GPU measurement) report template.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    paths = get_paths()
    try:
        if args.pending_template:
            output_dir = args.output_dir or (paths.results_dir / "benchmark")
            paths_written = write_pending_feasibility_report(output_dir=output_dir)
            print(
                json.dumps(
                    {
                        "status": "pending_report_written",
                        "files": [str(path) for path in paths_written.values()],
                    },
                    sort_keys=True,
                )
            )
            return 0
        if not args.model or not args.run_id:
            parser.error("--model and --run-id are required unless --pending-template is used")
        spec = get_model_spec(args.model)
        mode = args.execution_mode or spec.default_execution_mode
        private_root = args.private_root or (paths.results_private / "benchmark")
        output_dir = args.output_dir or (paths.results_dir / "benchmark" / args.run_id / spec.key)
        report = consolidate_benchmark(
            private_root=private_root,
            run_id=args.run_id,
            model_key=spec.key,
            execution_mode=mode,
            expected_worker_count=args.expected_workers,
            protocol_path=args.protocol_config,
        )
        exported = write_feasibility_exports(report, output_dir)
        print(report["feasibility_markdown"])
        print(
            json.dumps(
                {
                    "status": "consolidated",
                    "model_key": spec.key,
                    "execution_mode": mode,
                    "verified_completeness": report["verified_completeness"],
                    "headline_batch_size": report["metrics"]["headline_batch_size"],
                    "files": {key: str(path) for key, path in exported.items()},
                },
                sort_keys=True,
            )
        )
        return 0
    except KeyError as exc:
        parser.error(str(exc))
    except (
        BenchmarkConsolidationError,
        BenchmarkStateError,
        SyntheticOnlyViolation,
        PrivacyViolationError,
        ValueError,
    ) as exc:
        print(
            json.dumps(
                {
                    "status": "consolidation_failed",
                    "exception_type": type(exc).__name__,
                    "message": str(exc),
                },
                sort_keys=True,
            ),
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())
