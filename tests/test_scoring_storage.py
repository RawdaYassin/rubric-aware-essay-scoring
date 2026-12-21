"""Tests for atomic private scoring persistence, integrity and containment."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from aes.backends.base import GenerationConfig, ModelIdentity, success_response
from aes.config import get_paths
from aes.data.privacy import PrivacyViolationError
from aes.prompts.builder import build_prompt
from aes.scoring import (
    CHECKPOINT_SCHEMA_VERSION,
    CorruptedArtifactError,
    CorruptedCheckpointError,
    MissingCheckpointError,
    ScoringResultStore,
    StorageConflictError,
    build_scoring_request_identity,
)
from scoring_test_utils import build_scoring_context


def _identity(context: dict[str, Any], *, repeat: int = 1):
    model = ModelIdentity("synthetic/model-a", "rev-0001")
    generation = GenerationConfig()
    built = build_prompt(
        essay_text=context["essay"],
        writing_prompt=context["prompt"],
        condition="full",
        rubric_payload=context["payloads"]["full"],
    )
    return build_scoring_request_identity(
        dataset_version="ellipse-synthetic-v1",
        essay_id="SYNTHETIC-SECRET-ESSAY-ID",
        essay_text=context["essay"],
        model=model,
        condition="full",
        repeat=repeat,
        configuration=context["configuration"],
        generation=generation,
        prompt_messages=built.messages,
    )


def _checkpoint(
    request_id: str,
    *,
    status: str = "in_progress",
    completed: bool = False,
    selected_attempt: int | None = None,
    selected_generation_attempt: int | None = None,
    attempt_count: int = 0,
) -> dict[str, Any]:
    return {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "request_id": request_id,
        "status": status,
        "completed": completed,
        "selected_attempt": selected_attempt,
        "selected_generation_attempt": selected_generation_attempt,
        "backend_call_count": 0,
        "transport_retry_count": 0,
        "regeneration_count": 0,
        "attempt_count": attempt_count,
        "run_start_attempt_number": 1,
        "ambiguous_restart_count": 0,
        "last_generation_attempt": 0,
    }


def test_atomic_private_persistence_layout_and_no_overwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    context = build_scoring_context(tmp_path / "rubric")
    identity = _identity(context)
    paths = get_paths(root=tmp_path / "project")
    store = ScoringResultStore.for_project(paths)
    assert str(store.root).startswith(str(tmp_path / "project" / "results" / "private"))

    manifest = {
        "configuration_sha256": context["configuration"].configuration_sha256,
        "prompt_messages": build_prompt(
            essay_text=context["essay"],
            writing_prompt=context["prompt"],
            condition="full",
            rubric_payload=context["payloads"]["full"],
        ).messages,
    }
    store.initialize_request(identity, manifest)
    request_payload = store.load_request(identity.request_id)
    assert request_payload["identity"]["request_id"] == identity.request_id
    with pytest.raises(MissingCheckpointError):
        store.load_checkpoint(identity.request_id)

    checkpoint = _checkpoint(identity.request_id)
    store.write_checkpoint(identity.request_id, checkpoint)
    attempt_payload = {
        "attempt_number": 1,
        "generation_attempt": 1,
        "is_transport_retry": False,
        "is_regeneration": False,
        "backend_response": success_response(
            "CANARY_RAW_RESPONSE_TEXT"
        ).to_private_dict(),
        "scoring_result": None,
    }
    store.write_attempt(identity.request_id, 1, attempt_payload)
    # Idempotent identical write is allowed.
    store.write_attempt(identity.request_id, 1, attempt_payload)
    # Differing immutable attempt overwrite is refused.
    changed = dict(attempt_payload)
    changed["backend_response"] = success_response("different").to_private_dict()
    with pytest.raises(StorageConflictError):
        store.write_attempt(identity.request_id, 1, changed)

    result_payload = {"request_id": identity.request_id, "result": {"x": 1}}
    store.write_result(identity.request_id, result_payload)
    store.write_result(identity.request_id, result_payload)
    with pytest.raises(StorageConflictError):
        store.write_result(
            identity.request_id, {"request_id": identity.request_id, "result": {"x": 2}}
        )

    # Completed checkpoints cannot be modified.
    completed = _checkpoint(
        identity.request_id,
        status="completed",
        completed=True,
        selected_attempt=1,
        selected_generation_attempt=1,
        attempt_count=1,
    )
    store.write_checkpoint(identity.request_id, completed)
    with pytest.raises(StorageConflictError):
        store.write_checkpoint(identity.request_id, _checkpoint(identity.request_id))

    # Integrity envelope and no temporary files remain.
    request_dir = store._request_dir(identity.request_id)
    for path in request_dir.rglob("*.json"):
        document = json.loads(path.read_text(encoding="utf-8"))
        assert document["store_schema_version"] == "aes.scoring_store.v1"
        assert len(document["payload_sha256"]) == 64
    assert not list(request_dir.rglob(".tmp-*"))

    # Atomic replacement failure preserves the previous valid checkpoint.
    other_identity = _identity(context, repeat=2)
    store.initialize_request(other_identity, {})
    other_checkpoint = _checkpoint(other_identity.request_id)
    store.write_checkpoint(other_identity.request_id, other_checkpoint)
    original_replace = __import__("os").replace

    def failing_replace(src, dst):
        if str(dst).endswith("checkpoint.json"):
            raise OSError("simulated atomic replacement failure")
        return original_replace(src, dst)

    monkeypatch.setattr("aes.scoring.storage.os.replace", failing_replace)
    changed_checkpoint = dict(other_checkpoint, backend_call_count=5)
    with pytest.raises(OSError, match="simulated"):
        store.write_checkpoint(other_identity.request_id, changed_checkpoint)
    assert store.load_checkpoint(other_identity.request_id) == other_checkpoint
    assert not list(
        store._request_dir(other_identity.request_id).rglob(".tmp-*")
    )


def test_public_summary_never_exposes_student_text_or_raw_response(
    tmp_path: Path,
) -> None:
    context = build_scoring_context(tmp_path / "rubric")
    identity = _identity(context)
    store = ScoringResultStore(tmp_path / "private-store")
    store.initialize_request(identity, {"prompt_messages": ["SECRET_ESSAY_CANARY"]})
    store.write_checkpoint(
        identity.request_id,
        _checkpoint(identity.request_id, attempt_count=1),
    )
    store.write_attempt(
        identity.request_id,
        1,
        {
            "attempt_number": 1,
            "generation_attempt": 1,
            "is_transport_retry": False,
            "is_regeneration": False,
            "backend_response": success_response(
                "SECRET_RAW_RESPONSE_CANARY"
            ).to_private_dict(),
            "scoring_result": None,
        },
    )
    summary = store.public_summary(identity.request_id)
    text = json.dumps(summary, sort_keys=True)
    assert "SECRET_ESSAY_CANARY" not in text
    assert "SECRET_RAW_RESPONSE_CANARY" not in text
    assert "essay_id" not in text
    assert summary["status"] == "in_progress"
    assert summary["backend_call_count"] == 0
    aggregate = store.aggregate_public_summary([identity.request_id])
    aggregate_text = json.dumps(aggregate, sort_keys=True)
    assert "SECRET" not in aggregate_text
    assert aggregate["request_count"] == 1


def test_corrupted_and_missing_checkpoints_and_attempts_are_detected(
    tmp_path: Path,
) -> None:
    context = build_scoring_context(tmp_path / "rubric")
    identity = _identity(context)
    request_id = identity.request_id
    store = ScoringResultStore(tmp_path / "private-store")
    store.initialize_request(identity, {})
    # Request exists without checkpoint.
    with pytest.raises(MissingCheckpointError):
        store.load_checkpoint(request_id)

    store.write_checkpoint(request_id, _checkpoint(request_id))
    checkpoint_path = store._request_dir(request_id) / "checkpoint.json"
    original = checkpoint_path.read_text(encoding="utf-8")
    # Payload-hash tampering is detected.
    tampered = json.loads(original)
    tampered["payload"]["backend_call_count"] = 99
    checkpoint_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(CorruptedArtifactError, match="integrity"):
        store.load_checkpoint(request_id)
    # Malformed JSON is detected.
    checkpoint_path.write_text("{not json", encoding="utf-8")
    with pytest.raises(CorruptedArtifactError, match="not valid JSON"):
        store.load_checkpoint(request_id)
    checkpoint_path.write_text(original, encoding="utf-8")

    # Missing attempt referenced by checkpoint is detected.
    store.write_checkpoint(
        request_id, _checkpoint(request_id, attempt_count=1)
    )
    with pytest.raises(CorruptedCheckpointError, match="attempt_count"):
        store.verify_checkpoint_integrity(request_id)

    # Corrupted attempt envelope is detected.
    attempt = {
        "attempt_number": 1,
        "generation_attempt": 1,
        "is_transport_retry": False,
        "is_regeneration": False,
        "backend_response": success_response("ok").to_private_dict(),
        "scoring_result": None,
    }
    store.write_attempt(request_id, 1, attempt)
    attempt_path = store.attempt_path(request_id, 1)
    attempt_path.write_text(
        attempt_path.read_text(encoding="utf-8").replace('"ok"', '"corrupted"'),
        encoding="utf-8",
    )
    with pytest.raises(CorruptedArtifactError):
        store.load_attempts(request_id)

    # Non-contiguous attempt files are detected.
    attempt_path.unlink()
    store.write_attempt(request_id, 2, {**attempt, "attempt_number": 2})
    with pytest.raises(CorruptedCheckpointError, match="contiguous"):
        store.load_attempts(request_id)
    attempt_dir = store.attempt_path(request_id, 2).parent
    (attempt_dir / "000001.json").write_text("{}", encoding="utf-8")
    with pytest.raises(CorruptedArtifactError):
        store.load_attempts(request_id)


def test_private_store_containment_rejects_traversal_and_symlinks(
    tmp_path: Path,
) -> None:
    store = ScoringResultStore(tmp_path / "private-root")
    with pytest.raises(PrivacyViolationError):
        store.load_checkpoint("../escape")
    with pytest.raises(PrivacyViolationError):
        store.load_checkpoint("A" * 64)
    with pytest.raises(ValueError):
        store.attempt_path("0" * 64, 0)

    outside = tmp_path / "outside"
    outside.mkdir()
    identity = _identity(build_scoring_context(tmp_path / "rubric"))
    store.root.mkdir(parents=True)
    (store.root / identity.request_id).symlink_to(
        outside, target_is_directory=True
    )
    with pytest.raises(PrivacyViolationError, match="symbolic link"):
        store.load_checkpoint(identity.request_id)
    with pytest.raises(PrivacyViolationError, match="symbolic link"):
        store.initialize_request(identity, {})
