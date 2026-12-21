#!/usr/bin/env python3
"""Prefetch one pinned T04 checkpoint into the cloud runtime cache.

Cloud GPU runtime only. Refuses to run without the explicit cloud guard and
without CUDA visibility so no large model weights are downloaded locally.
The prefetch step is outside benchmark timing; subsequent benchmark runs use
``--local-files-only`` so measured model load time reflects local disk load.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from aes.backends.hf_models import get_model_spec


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--cache-dir", required=True, help="HF hub cache directory on the cloud runtime.")
    parser.add_argument("--protocol-config", default=None)
    args = parser.parse_args(argv)
    if os.environ.get("AES_ALLOW_CLOUD_GPU_INSTALL") != "cloud-only":
        print(
            json.dumps(
                {
                    "status": "refused",
                    "message": "Set AES_ALLOW_CLOUD_GPU_INSTALL=cloud-only inside the cloud GPU runtime",
                }
            ),
            file=sys.stderr,
        )
        return 2
    try:
        spec = get_model_spec(args.model)
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; refusing cloud checkpoint prefetch")
        from huggingface_hub import snapshot_download
    except Exception as exc:
        print(
            json.dumps(
                {"status": "prefetch_error", "exception_type": type(exc).__name__, "message": str(exc)},
                sort_keys=True,
            ),
            file=sys.stderr,
        )
        return 1
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    cache_dir = Path(args.cache_dir).expanduser()
    cache_dir.mkdir(parents=True, exist_ok=True)
    try:
        snapshot = snapshot_download(
            repo_id=spec.model_id,
            revision=spec.revision,
            cache_dir=str(cache_dir),
            token=token,
            local_files_only=False,
        )
    except Exception as exc:
        text = str(exc).casefold()
        if any(marker in text for marker in ("gated", "401", "403", "access")):
            code = "gated_access_denied"
        else:
            code = "prefetch_failed"
        print(
            json.dumps(
                {"status": code, "model_id": spec.model_id, "revision": spec.revision, "exception_type": type(exc).__name__},
                sort_keys=True,
            ),
            file=sys.stderr,
        )
        return 1
    # Do not print the local cache path (may contain runtime-specific paths); report counts only.
    snapshot_path = Path(snapshot)
    file_count = 0
    total_bytes = 0
    for path in snapshot_path.rglob("*"):
        if path.is_file():
            file_count += 1
            try:
                total_bytes += path.stat().st_size
            except OSError:
                pass
    print(
        json.dumps(
            {
                "status": "prefetched_pinned_checkpoint",
                "synthetic_only": True,
                "model_id": spec.model_id,
                "revision": spec.revision,
                "tokenizer_revision": spec.tokenizer_revision,
                "file_count": file_count,
                "total_bytes": total_bytes,
                "total_gib": round(total_bytes / (1024**3), 3),
                "model_weights_downloaded_to_cloud_cache_only": True,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
