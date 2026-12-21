#!/usr/bin/env python3
"""Launch independent synthetic T04 replica workers on separate cloud GPUs.

Each worker receives its own visible CUDA device and writes to a disjoint
private worker store. Consolidation happens separately after all workers exit,
so T03 single-writer storage is never shared across processes.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from aes.backends.hf_models import get_model_spec


def _parse_gpus(value: str) -> tuple[str, ...]:
    parts = [part.strip() for part in value.split(",") if part.strip()]
    if not parts:
        raise argparse.ArgumentTypeError("--gpus must list at least one GPU id")
    if len(set(parts)) != len(parts):
        raise argparse.ArgumentTypeError("--gpus must not repeat a GPU id")
    return tuple(parts)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Registered model key or id.")
    parser.add_argument(
        "--gpus",
        default="0,1",
        help="Comma-separated physical GPU ids visible on the cloud runtime (default 0,1).",
    )
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--private-root", type=Path, default=None)
    parser.add_argument("--protocol-config", type=Path, default=None)
    parser.add_argument("--batch-sizes", default="1,2,4,8")
    parser.add_argument("--workload-tokens", default="256,512,1024,2048")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--max-memory-gib", type=float, default=14.0)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--allow-ambiguous-restart", action="store_true")
    parser.add_argument("--skip-smoke", action="store_true")
    parser.add_argument(
        "--python",
        default=sys.executable,
        help="Python interpreter used for child workers (default current interpreter).",
    )
    parser.add_argument("--json", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        spec = get_model_spec(args.model)
        if spec.min_gpus > 1:
            parser.error(
                f"{spec.key} requires shard execution across multiple GPUs; "
                "use run_model_benchmark.py --execution-mode shard instead of replicas"
            )
        gpus = _parse_gpus(args.gpus)
        if len(gpus) > 2:
            parser.error("T04 replica benchmarking targets at most two T4 GPUs")
        run_id = args.run_id or datetime.now(timezone.utc).strftime("t04-%Y%m%dT%H%M%SZ")
    except (KeyError, ValueError) as exc:
        parser.error(str(exc))

    script = Path(__file__).resolve().with_name("run_model_benchmark.py")
    processes: list[subprocess.Popen[str]] = []
    env_base = os.environ.copy()
    repo_root = Path(__file__).resolve().parents[1]
    import_paths = [str(repo_root / "src")]
    if env_base.get("PYTHONPATH"):
        import_paths.append(env_base["PYTHONPATH"])
    env_base["PYTHONPATH"] = os.pathsep.join(import_paths)
    for index, gpu in enumerate(gpus):
        command = [
            args.python,
            str(script),
            "--model",
            spec.key,
            "--execution-mode",
            "replica",
            "--worker-index",
            str(index),
            "--worker-count",
            str(len(gpus)),
            "--run-id",
            run_id,
            "--batch-sizes",
            args.batch_sizes,
            "--workload-tokens",
            args.workload_tokens,
            "--repeats",
            str(args.repeats),
            "--max-memory-gib",
            str(args.max_memory_gib),
            "--gpu-ids",
            "0",
            "--json",
        ]
        if args.private_root is not None:
            command.extend(["--private-root", str(args.private_root)])
        if args.protocol_config is not None:
            command.extend(["--protocol-config", str(args.protocol_config)])
        if args.cache_dir is not None:
            command.extend(["--cache-dir", args.cache_dir])
        if args.local_files_only:
            command.append("--local-files-only")
        if args.allow_ambiguous_restart:
            command.append("--allow-ambiguous-restart")
        if args.skip_smoke:
            command.append("--skip-smoke")
        env = env_base.copy()
        env["CUDA_VISIBLE_DEVICES"] = gpu
        processes.append(
            subprocess.Popen(
                command,
                cwd=repo_root,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
        )

    results: list[dict[str, object]] = []
    failed = False
    for index, process in enumerate(processes):
        stdout, stderr = process.communicate()
        record: dict[str, object] = {
            "worker_index": index,
            "physical_gpu": gpus[index],
            "returncode": process.returncode,
            "stdout": stdout.strip(),
            "stderr": stderr.strip()[-4000:],
        }
        results.append(record)
        if process.returncode != 0:
            failed = True
    if args.json:
        print(
            json.dumps(
                {
                    "status": "replica_workers_failed" if failed else "replica_workers_completed",
                    "run_id": run_id,
                    "model_key": spec.key,
                    "worker_count": len(gpus),
                    "workers": results,
                },
                sort_keys=True,
                ensure_ascii=False,
            )
        )
    else:
        for record in results:
            print(
                f"worker {record['worker_index']} (GPU {record['physical_gpu']}): "
                f"exit={record['returncode']}"
            )
            if record["stdout"]:
                print(record["stdout"])
            if record["stderr"]:
                print(record["stderr"], file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
