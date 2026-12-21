#!/usr/bin/env python3
"""Verify T04 pinned model registry and protocol policy invariants.

This check is local and downloads no model weights. Optional
``--check-remote-metadata`` fetches public Hugging Face model metadata (not
weights) to verify revision availability and gating status.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.error
import urllib.request
from typing import Any

from aes.backends.hf_models import MODEL_ORDER, MODEL_SPECS, model_specs_public
from aes.config import get_paths, load_protocol

_REVISION = re.compile(r"^[0-9a-f]{40}$")


def _remote_metadata(model_id: str) -> dict[str, Any]:
    url = f"https://huggingface.co/api/models/{model_id}"
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "rubric-aes-t04-model-check/1.0"},
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        payload = json.loads(response.read().decode("utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Hugging Face metadata response is not an object")
    return payload


def run_checks(
    *, protocol_path: str | None = None, check_remote_metadata: bool = False
) -> dict[str, Any]:
    protocol = load_protocol(protocol_path)
    checks: dict[str, bool] = {}
    errors: list[str] = []
    model_reports: list[dict[str, Any]] = []

    checks["registry_nonempty"] = bool(MODEL_SPECS)
    checks["four_planned_models"] = set(MODEL_ORDER) == set(MODEL_SPECS) and len(MODEL_ORDER) == 4
    if not checks["registry_nonempty"] or not checks["four_planned_models"]:
        errors.append("Model registry does not contain the four planned model keys")

    seen_ids: set[str] = set()
    seen_revisions: set[str] = set()
    revision_valid = True
    ids_unique = True
    ids_immutable_revisions = True
    for key in MODEL_ORDER:
        spec = MODEL_SPECS[key]
        if spec.model_id in seen_ids:
            ids_unique = False
        seen_ids.add(spec.model_id)
        if spec.revision in seen_revisions:
            ids_unique = False
        seen_revisions.add(spec.revision)
        if not _REVISION.fullmatch(spec.revision) or not _REVISION.fullmatch(
            spec.tokenizer_revision
        ):
            revision_valid = False
            ids_immutable_revisions = False
        report: dict[str, Any] = {
            "key": spec.key,
            "model_id": spec.model_id,
            "revision": spec.revision,
            "tokenizer_revision": spec.tokenizer_revision,
            "minimum_gpus": spec.min_gpus,
            "gated": spec.gated,
        }
        if check_remote_metadata:
            try:
                metadata = _remote_metadata(spec.model_id)
                remote_sha = metadata.get("sha")
                remote_gated = bool(metadata.get("gated"))
                report["remote"] = {
                    "verified": True,
                    "sha": remote_sha,
                    "gated": remote_gated,
                    "matches_revision": remote_sha == spec.revision,
                    "matches_gating": remote_gated == spec.gated,
                }
                if remote_sha != spec.revision:
                    errors.append(f"{spec.key}: remote revision differs from pinned SHA")
                if remote_gated != spec.gated:
                    errors.append(f"{spec.key}: remote gating status differs from registry")
            except (urllib.error.URLError, TimeoutError, ValueError, OSError) as exc:
                report["remote"] = {
                    "verified": False,
                    "error_type": type(exc).__name__,
                }
                errors.append(f"{spec.key}: remote metadata check failed")
        model_reports.append(report)

    checks["model_ids_and_revisions_unique"] = ids_unique
    checks["immutable_40hex_revisions"] = revision_valid and ids_immutable_revisions

    protocol_models = protocol.get("models")
    planned_ids = [
        item.get("id") for item in protocol_models or [] if isinstance(item, dict)
    ]
    registry_ids = {spec.model_id for spec in MODEL_SPECS.values()}
    checks["protocol_models_match_registry"] = (
        isinstance(protocol_models, list)
        and len(planned_ids) == len(registry_ids)
        and set(planned_ids) == registry_ids
    )
    protocol_revision_status: list[dict[str, Any]] = []
    for item in protocol_models or []:
        if not isinstance(item, dict):
            continue
        spec = next((s for s in MODEL_SPECS.values() if s.model_id == item.get("id")), None)
        protocol_revision_status.append(
            {
                "id": item.get("id"),
                "role": item.get("role"),
                "protocol_revision": item.get("revision"),
                "registry_revision": spec.revision if spec else None,
                "initial_protocol_unfrozen": item.get("revision") is None,
                "matches_registry_if_set": (
                    item.get("revision") is None
                    or (spec is not None and item.get("revision") == spec.revision)
                ),
            }
        )
    checks["protocol_held_out_execution_disabled"] = (
        protocol.get("held_out_execution_authorized") is False
    )
    generation = protocol.get("generation_proposed")
    checks["protocol_approved_generation_policy"] = (
        isinstance(generation, dict)
        and generation.get("seed") == 42
        and generation.get("do_sample") is False
        and generation.get("repetition_penalty") == 1.0
        and generation.get("max_new_tokens") == 1024
        and generation.get("truncation") is False
        and generation.get("paid_api_allowed") is False
    )
    checks["protocol_three_conditions"] = protocol.get("conditions") == [
        "full",
        "names",
        "shuffled",
    ]
    repeat = protocol.get("repeat_proposed")
    checks["protocol_repeat_policy_present"] = (
        isinstance(repeat, dict)
        and repeat.get("total_runs_on_repeat_subset") == 3
        and repeat.get("subset_target_n") == 50
    )
    for name, passed in checks.items():
        if not passed:
            errors.append(f"check failed: {name}")
    if check_remote_metadata:
        remote_ok = all(
            bool(report.get("remote", {}).get("verified"))
            and report["remote"].get("matches_revision") is True
            and report["remote"].get("matches_gating") is True
            for report in model_reports
        )
        checks["remote_metadata_verified"] = remote_ok
        if not remote_ok:
            errors.append("one or more remote model metadata checks failed")

    return {
        "schema_version": "aes.t04_model_registry_check.v1",
        "status": "passed" if not errors else "failed",
        "all_checks_passed": not errors,
        "checks": checks,
        "errors": errors,
        "models": model_reports,
        "protocol_revision_status": protocol_revision_status,
        "protocol_held_out_execution_authorized": protocol.get(
            "held_out_execution_authorized"
        ),
        "registry_public": model_specs_public(),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol-config", default=None)
    parser.add_argument("--check-remote-metadata", action="store_true")
    args = parser.parse_args(argv)
    try:
        report = run_checks(
            protocol_path=args.protocol_config,
            check_remote_metadata=bool(args.check_remote_metadata),
        )
    except Exception as exc:
        print(
            json.dumps(
                {"status": "error", "exception_type": type(exc).__name__, "message": str(exc)},
                sort_keys=True,
            )
        )
        return 1
    print(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False))
    return 0 if report["all_checks_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
