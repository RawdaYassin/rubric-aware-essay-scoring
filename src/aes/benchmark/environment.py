"""Privacy-safe environment capture for GPU feasibility benchmarking."""

from __future__ import annotations

import importlib
import importlib.metadata
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping

from aes.config import load_protocol

_RUNTIME_PACKAGES: tuple[str, ...] = (
    "torch",
    "transformers",
    "accelerate",
    "bitsandbytes",
    "sentencepiece",
    "protobuf",
    "tokenizers",
    "safetensors",
    "huggingface-hub",
    "numpy",
    "pandas",
)
_REPO_ROOT = Path(__file__).resolve().parents[3]


def _version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _git_metadata() -> dict[str, Any]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=_REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout.strip()
    except Exception:
        commit = None
    try:
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=_REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout
        dirty: bool | None = bool(status.strip())
    except Exception:
        dirty = None
    return {"commit": commit or None, "working_tree_dirty": dirty}


def _torch_diagnostics() -> dict[str, Any]:
    info: dict[str, Any] = {
        "imported": False,
        "cuda_available": False,
        "device_count": 0,
        "devices": [],
        "bf16_supported": False,
        "torch_version": None,
        "cuda_version": None,
        "cudnn_version": None,
    }
    try:
        torch = importlib.import_module("torch")
    except Exception:
        return info
    info["imported"] = True
    info["torch_version"] = getattr(torch, "__version__", None)
    version = getattr(torch, "version", None)
    info["cuda_version"] = getattr(version, "cuda", None) if version else None
    info["cudnn_version"] = getattr(version, "cudnn", None) if version else None
    cuda = getattr(torch, "cuda", None)
    if cuda is None:
        return info
    try:
        available = bool(cuda.is_available())
    except Exception:
        return info
    info["cuda_available"] = available
    if not available:
        return info
    try:
        count = int(cuda.device_count())
    except Exception:
        return info
    info["device_count"] = count
    devices: list[dict[str, Any]] = []
    for index in range(count):
        device: dict[str, Any] = {"index": index}
        try:
            device["name"] = str(cuda.get_device_name(index))
        except Exception:
            device["name"] = None
        try:
            properties = cuda.get_device_properties(index)
            total = getattr(properties, "total_memory", None)
            device["total_memory_bytes"] = int(total) if total is not None else None
            major = getattr(properties, "major", None)
            minor = getattr(properties, "minor", None)
            device["compute_capability"] = (
                f"{major}.{minor}" if major is not None and minor is not None else None
            )
        except Exception:
            device["total_memory_bytes"] = None
            device["compute_capability"] = None
        devices.append(device)
    info["devices"] = devices
    support = getattr(cuda, "is_bf16_supported", None)
    if support is not None:
        try:
            info["bf16_supported"] = bool(support())
        except Exception:
            info["bf16_supported"] = False
    return info


def _nvidia_smi_diagnostics() -> list[dict[str, Any]]:
    try:
        completed = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,driver_version",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except Exception:
        return []
    devices: list[dict[str, Any]] = []
    for line in completed.stdout.strip().splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 4:
            continue
        try:
            index = int(parts[0])
            memory_mib = int(float(parts[2]))
        except ValueError:
            continue
        devices.append(
            {
                "index": index,
                "name": parts[1],
                "memory_total_mib": memory_mib,
                "driver_version": parts[3],
            }
        )
    return devices


def capture_environment(
    *,
    include_gpu: bool = True,
    protocol_path: str | Path | None = None,
) -> dict[str, Any]:
    """Capture public-safe runtime metadata (no tokens, usernames or essay data)."""
    protocol: Mapping[str, Any]
    try:
        protocol = load_protocol(protocol_path)
        held_out = protocol.get("held_out_execution_authorized")
        protocol_meta = {
            "held_out_execution_authorized": held_out,
            "protocol_date_cairo": protocol.get("protocol_date_cairo"),
            "models_planned": [
                model.get("id")
                for model in protocol.get("models", [])
                if isinstance(model, Mapping)
            ],
        }
    except Exception:
        protocol_meta = {"held_out_execution_authorized": None}
    payload: dict[str, Any] = {
        "schema_version": "aes.t04_environment.v1",
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
        },
        "dependencies": {name: _version(name) for name in _RUNTIME_PACKAGES},
        "git": _git_metadata(),
        "protocol": protocol_meta,
        "hf_token_present": bool(
            __import__("os").environ.get("HF_TOKEN")
            or __import__("os").environ.get("HUGGING_FACE_HUB_TOKEN")
        ),
        "python_executable_kind": "venv" if sys.prefix != sys.base_prefix else "system",
    }
    if include_gpu:
        payload["torch_gpu"] = _torch_diagnostics()
        payload["nvidia_smi"] = _nvidia_smi_diagnostics()
    return payload
