"""Tests for the model-independent backend contract and deterministic mocks."""

from __future__ import annotations

import pytest

from aes.backends import (
    BackendFailure,
    BackendMessage,
    BackendRequest,
    BackendResponse,
    ExecutionStatus,
    FailureKind,
    GenerationConfig,
    InferenceBackend,
    ModelIdentity,
    ScriptedMockBackend,
    StaticMockBackend,
    failure_response,
    messages_from_dicts,
    permanent_failure,
    resource_failure,
    success_response,
    transient_failure,
    truncation_response,
)


def _request(**overrides):
    messages = (
        BackendMessage(role="system", content="Fixed system instruction."),
        BackendMessage(role="user", content="Fixed user message."),
    )
    model = ModelIdentity(model_id="synthetic/model", revision="commit-abc123")
    generation = GenerationConfig()
    return BackendRequest(
        messages=overrides.get("messages", messages),
        model=overrides.get("model", model),
        generation=overrides.get("generation", generation),
    )


def test_backend_contract_and_deterministic_mock_compliance() -> None:
    request = _request()
    backend = ScriptedMockBackend(
        [
            success_response("first", input_tokens=10, output_tokens=4),
            transient_failure("timeout", "Timed out"),
        ]
    )
    assert isinstance(backend, InferenceBackend)
    assert backend.backend_id == "mock.scripted.v1"
    first = backend.generate(request)
    assert isinstance(first, BackendResponse)
    assert first.status is ExecutionStatus.SUCCESS
    assert first.succeeded is True
    assert first.raw_text == "first"
    assert first.input_tokens == 10
    assert first.output_tokens == 4
    second = backend.generate(request)
    assert second.status is ExecutionStatus.TRANSIENT_FAILURE
    assert second.succeeded is False
    assert second.failure is not None
    assert second.failure.kind is FailureKind.TRANSIENT
    assert backend.call_count == 2
    assert backend.requests == [request, request]
    with pytest.raises(RuntimeError, match="exhausted"):
        backend.generate(request)

    static = StaticMockBackend(success_response("constant"))
    assert isinstance(static, InferenceBackend)
    assert static.generate(request).raw_text == "constant"
    assert static.generate(request).raw_text == "constant"
    assert static.call_count == 2


def test_backend_request_structured_messages_and_prompt_hash() -> None:
    request = _request()
    assert [message.role for message in request.messages] == ["system", "user"]
    assert request.messages[0].content == "Fixed system instruction."
    assert len(request.messages_sha256()) == 64
    assert request.messages_sha256() == _request().messages_sha256()
    different = _request(
        messages=messages_from_dicts(
            [
                {"role": "system", "content": "Fixed system instruction."},
                {"role": "user", "content": "Different user message."},
            ]
        )
    )
    assert different.messages_sha256() != request.messages_sha256()
    with pytest.raises(ValueError):
        BackendMessage(role="assistant", content="Nope")
    with pytest.raises(ValueError, match="exactly one system"):
        BackendRequest(
            messages=(
                BackendMessage(role="user", content="Only user"),
            ),
            model=request.model,
            generation=request.generation,
        )


def test_model_identity_rejects_mutable_revision_and_empty_fields() -> None:
    assert ModelIdentity("model", "rev-1").to_dict() == {
        "model_id": "model",
        "revision": "rev-1",
    }
    for mutable in ("latest", "main", "master", "HEAD", " Latest "):
        with pytest.raises(ValueError, match="immutable"):
            ModelIdentity("model", mutable)
    with pytest.raises(ValueError):
        ModelIdentity("", "rev-1")
    with pytest.raises(ValueError):
        ModelIdentity("model", "")


def test_generation_config_effective_hash_and_validation() -> None:
    base = GenerationConfig()
    assert base.do_sample is False
    assert base.seed == 42
    assert base.max_new_tokens == 1024
    assert base.configuration_sha256() == GenerationConfig().configuration_sha256()
    assert base.configuration_sha256() != GenerationConfig(
        max_new_tokens=512
    ).configuration_sha256()
    assert base.configuration_sha256() != GenerationConfig(
        seed=43
    ).configuration_sha256()
    assert base.configuration_sha256() != GenerationConfig(
        extra={"device": "cpu"}
    ).configuration_sha256()
    sampled = GenerationConfig(do_sample=True, temperature=0.7, top_p=0.9)
    assert sampled.temperature == 0.7
    assert sampled.configuration_sha256() != base.configuration_sha256()
    with pytest.raises(ValueError, match="temperature"):
        GenerationConfig(do_sample=False, temperature=0.7)
    with pytest.raises(ValueError, match="top_p"):
        GenerationConfig(do_sample=False, top_p=0.9)
    with pytest.raises(ValueError):
        GenerationConfig(max_new_tokens=0)
    with pytest.raises(ValueError):
        GenerationConfig(repetition_penalty=0.0)


def test_failure_classification_distinguishes_all_five_outcomes() -> None:
    success = success_response("text")
    transient = transient_failure("rate_limited", "Retry later")
    permanent = permanent_failure("auth_error", "Invalid credentials")
    truncated = truncation_response('{"partial": true')
    resource = resource_failure("oom", "Out of memory")

    assert success.status is ExecutionStatus.SUCCESS
    assert success.failure is None
    assert success.usable_text == "text"

    assert transient.status is ExecutionStatus.TRANSIENT_FAILURE
    assert transient.failure.kind is FailureKind.TRANSIENT
    assert transient.failure.transport_retryable is True
    assert transient.failure.regeneration_eligible is False
    assert transient.raw_text is None

    assert permanent.status is ExecutionStatus.PERMANENT_FAILURE
    assert permanent.failure.kind is FailureKind.PERMANENT
    assert permanent.failure.transport_retryable is False
    assert permanent.failure.regeneration_eligible is False

    assert truncated.status is ExecutionStatus.TRUNCATION
    assert truncated.failure.kind is FailureKind.TRUNCATION
    assert truncated.failure.transport_retryable is False
    assert truncated.failure.regeneration_eligible is True
    assert truncated.usable_text == '{"partial": true'
    assert truncated.finish_reason == "length"

    assert resource.status is ExecutionStatus.RESOURCE_FAILURE
    assert resource.failure.kind is FailureKind.RESOURCE
    assert resource.failure.transport_retryable is False
    assert resource.failure.regeneration_eligible is False

    # Public serialization omits raw response text and backend metadata.
    private = truncated.to_private_dict()
    assert private["raw_text"] == '{"partial": true'
    public = truncated.to_public_dict()
    assert "raw_text" not in public
    assert public["failure"]["kind"] == "truncation"


def test_backend_response_validation_rejects_inconsistent_records() -> None:
    with pytest.raises(ValueError, match="requires raw_text"):
        BackendResponse(status=ExecutionStatus.SUCCESS)
    with pytest.raises(ValueError, match="cannot carry a failure"):
        BackendResponse(
            status=ExecutionStatus.SUCCESS,
            raw_text="ok",
            failure=BackendFailure(
                kind=FailureKind.PERMANENT, code="x", message="x"
            ),
        )
    with pytest.raises(ValueError, match="requires a structured failure"):
        BackendResponse(status=ExecutionStatus.PERMANENT_FAILURE)
    with pytest.raises(ValueError, match="disagree"):
        BackendResponse(
            status=ExecutionStatus.PERMANENT_FAILURE,
            failure=BackendFailure(
                kind=FailureKind.TRANSIENT, code="x", message="x"
            ),
        )
    with pytest.raises(ValueError, match="must not carry raw"):
        failure_response(FailureKind.TRANSIENT, "x", "x", raw_text="partial")
    with pytest.raises(ValueError):
        success_response("ok", input_tokens=-1)
    with pytest.raises(ValueError):
        success_response("ok", latency_seconds=float("nan"))
    # Private round-trip reconstruction.
    original = truncation_response("partial", input_tokens=5, output_tokens=7)
    restored = BackendResponse.from_private_dict(original.to_private_dict())
    assert restored == original
