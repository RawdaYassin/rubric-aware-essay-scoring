#!/usr/bin/env python3
"""Verify a cloud Tesla T4 runtime before loading pinned T04 checkpoints.

Checks CUDA availability, GPU count/name/memory, Python version, pinned GPU
dependency versions/imports, NF4 4-bit quantization on GPU and the preserved
held-out-disabled protocol flag. Downloads no model weights and prints no
tokens or secrets.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from aes.benchmark.environment import capture_environment
from aes.config import get_paths, load_protocol
from aes.data.privacy import write_public_json

EXPECTED_PACKAGES: dict[str, str] = {
    "torch": "2.9.1+cu126",
    "transformers": "4.57.6",
    "accelerate": "1.12.0",
    "bitsandbytes": "0.48.2",
    "sentencepiece": "0.2.1",
    "protobuf": "6.32.1",
    "huggingface-hub": "0.36.0",
    "safetensors": "0.6.2",
    "tokenizers": "0.22.1",
}
IMPORT_NAMES: dict[str, tuple[str, ...]] = {
    "torch": ("torch",),
    "transformers": ("transformers",),
    "accelerate": ("accelerate",),
    "bitsandbytes": ("bitsandbytes",),
    "sentencepiece": ("sentencepiece",),
    "protobuf": ("google.protobuf",),
    "huggingface-hub": ("huggingface_hub",),
    "safetensors": ("safetensors",),
    "tokenizers": ("tokenizers",),
}


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def build_verification_report(
    *,
    expected_gpus: int = 1,
    require_t4: bool = True,
    strict_versions: bool = True,
    require_cuda: bool = True,
    protocol_path: str | Path | None = None,
) -> dict[str, Any]:
    checks: dict[str, bool] = {}
    errors: list[str] = []
    python_info = sys.version_info
    checks["python_311_or_312"] = (python_info.major, python_info.minor) in {
        (3, 11),
        (3, 12),
    }
    if not checks["python_311_or_312"]:
        errors.append("Python runtime must be 3.11 or 3.12 for the pinned cloud wheels")

    dependency_records: dict[str, Any] = {}
    all_imports = True
    versions_ok = True
    for package, expected in EXPECTED_PACKAGES.items():
        installed = _package_version(package)
        import_ok = True
        import_error_type = None
        for module_name in IMPORT_NAMES[package]:
            try:
                importlib.import_module(module_name)
            except Exception as exc:  # pragma: no cover - cloud runtime check
                import_ok = False
                import_error_type = type(exc).__name__
                break
        all_imports = all_imports and import_ok
        version_match = installed == expected
        versions_ok = versions_ok and version_match
        dependency_records[package] = {
            "installed": installed,
            "expected": expected,
            "version_matches": version_match,
            "import_ok": import_ok,
            "import_error_type": import_error_type,
        }
    checks["all_pinned_packages_importable"] = all_imports
    checks["all_pinned_package_versions_match"] = versions_ok
    if not all_imports:
        errors.append("one or more pinned GPU packages failed to import")
    if strict_versions and not versions_ok:
        errors.append("one or more GPU package versions differ from requirements-gpu.txt")

    torch_module = None
    try:
        torch_module = importlib.import_module("torch")
    except Exception:
        torch_module = None

    cuda_available = False
    device_count = 0
    devices: list[dict[str, Any]] = []
    bf16_supported = None
    if torch_module is not None:
        cuda = getattr(torch_module, "cuda", None)
        if cuda is not None:
            try:
                cuda_available = bool(cuda.is_available())
            except Exception:
                cuda_available = False
            if cuda_available:
                try:
                    device_count = int(cuda.device_count())
                    for index in range(device_count):
                        props = cuda.get_device_properties(index)
                        total = getattr(props, "total_memory", None)
                        devices.append(
                            {
                                "index": index,
                                "name": str(cuda.get_device_name(index)),
                                "total_memory_bytes": (
                                    int(total) if total is not None else None
                                ),
                                "total_memory_gib": (
                                    round(int(total) / (1024**3), 3)
                                    if total is not None
                                    else None
                                ),
                                "compute_capability": (
                                    f"{getattr(props, 'major', '?')}."
                                    f"{getattr(props, 'minor', '?')}"
                                ),
                            }
                        )
                except Exception as exc:
                    devices = []
                    errors.append(
                        f"CUDA device property query failed: {type(exc).__name__}"
                    )
                support = getattr(cuda, "is_bf16_supported", None)
                if support is not None:
                    try:
                        bf16_supported = bool(support())
                    except Exception:
                        bf16_supported = None

    checks["cuda_available"] = cuda_available
    checks["minimum_gpu_count"] = device_count >= expected_gpus
    t4_names = all("T4" in device["name"] for device in devices) if devices else False
    checks["tesla_t4_devices"] = (not require_t4) or (bool(devices) and t4_names)
    memory_ok = bool(devices) and all(
        (device["total_memory_bytes"] or 0) >= int(14 * 1024**3) for device in devices
    )
    checks["minimum_gpu_memory_14gib"] = memory_ok
    compute_ok = bool(devices) and all(
        str(device.get("compute_capability", "")).startswith(("7.5", "8.", "9."))
        for device in devices
    )
    checks["supported_compute_capability"] = compute_ok
    if require_cuda and not cuda_available:
        errors.append("CUDA is not available in this runtime")
    if require_cuda and device_count < expected_gpus:
        errors.append(f"expected at least {expected_gpus} visible GPU(s)")
    if require_cuda and require_t4 and not (bool(devices) and t4_names):
        errors.append("expected Tesla T4 GPU device(s)")
    if require_cuda and not memory_ok:
        errors.append("GPU memory is below the 14 GiB feasibility threshold")
    if require_cuda and not compute_ok:
        errors.append("GPU compute capability does not support the pinned stack")

    checks["bitsandbytes_nf4_cuda_roundtrip"] = False
    if (
        require_cuda
        and cuda_available
        and torch_module is not None
        and dependency_records["bitsandbytes"]["import_ok"]
    ):
        try:
            bnb_functional = importlib.import_module("bitsandbytes.functional")
            sample = torch_module.randn(
                (64, 64), device="cuda", dtype=torch_module.float16
            )
            quantized, quant_state = bnb_functional.quantize_4bit(
                sample, quant_type="nf4", blocksize=64
            )
            dequantized = bnb_functional.dequantize_4bit(
                quantized,
                quant_state=quant_state,
            )
            shape_ok = tuple(dequantized.shape) == (64, 64)
            checks["bitsandbytes_nf4_cuda_roundtrip"] = shape_ok
            if not shape_ok:
                errors.append("bitsandbytes NF4 CUDA roundtrip returned an unexpected shape")
        except Exception as exc:
            errors.append(f"bitsandbytes NF4 CUDA roundtrip failed: {type(exc).__name__}")
    elif require_cuda:
        errors.append("bitsandbytes NF4 CUDA roundtrip could not run")
    else:
        checks["bitsandbytes_nf4_cuda_roundtrip"] = True

    protocol_ok = False
    held_out_flag: Any = None
    try:
        protocol = load_protocol(protocol_path)
        held_out_flag = protocol.get("held_out_execution_authorized")
        protocol_ok = held_out_flag is False
    except Exception:
        protocol_ok = False
    checks["protocol_held_out_execution_disabled"] = protocol_ok
    if not protocol_ok:
        errors.append(
            "held_out_execution_authorized must remain false in protocol.initial.json"
        )

    environment = capture_environment(include_gpu=False, protocol_path=protocol_path)
    report = {
        "schema_version": "aes.t04_gpu_environment_verification.v1",
        "status": "passed" if not errors else "failed",
        "all_checks_passed": not errors,
        "checks": checks,
        "errors": errors,
        "python": {
            "version": ".".join(str(part) for part in python_info[:3]),
            "major_minor": f"{python_info.major}.{python_info.minor}",
        },
        "dependencies": dependency_records,
        "cuda": {
            "available": cuda_available,
            "device_count": device_count,
            "bf16_supported": bf16_supported,
            "devices": devices,
            "torch_version": dependency_records["torch"]["installed"],
            "torch_cuda_version": (
                getattr(getattr(torch_module, "version", None), "cuda", None)
                if torch_module is not None
                else None
            ),
        },
        "expected_gpus": expected_gpus,
        "require_t4": require_t4,
        "strict_versions": strict_versions,
        "protocol_held_out_execution_authorized": held_out_flag,
        "environment": environment,
        "synthetic_only": True,
        "model_weights_downloaded": False,
    }
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-gpus", type=int, default=1)
    parser.add_argument("--require-t4", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--strict-versions", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--protocol-config", default=None)
    parser.add_argument("--output", type=Path, default=None, help="Public JSON output path (not under private/).")
    args = parser.parse_args(argv)
    report = build_verification_report(
        expected_gpus=args.expected_gpus,
        require_t4=args.require_t4,
        strict_versions=args.strict_versions,
        require_cuda=True,
        protocol_path=args.protocol_config,
    )
    if args.output is not None:
        if any(part.casefold() in {"private", "raw"} for part in args.output.parts):
            print("Refusing to write environment verification under private/raw path", file=sys.stderr)
            return 2
        write_public_json(args.output, report)
    print(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False))
    return 0 if report["all_checks_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
