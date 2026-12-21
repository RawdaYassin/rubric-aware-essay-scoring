"""End-to-end orchestration, retry, identity, persistence and recovery tests."""

from __future__ import annotations

import copy
import dataclasses
import json
from pathlib import Path
from typing import Any

import pytest

from aes.backends import (
    GenerationConfig,
    ModelIdentity,
    ScriptedMockBackend,
    StaticMockBackend,
    success_response,
    permanent_failure,
    resource_failure,
    transient_failure,
    truncation_response,
)
from aes.canonical_json import canonical_json_sha256
from aes.prompts.builder import build_prompt
from aes.rubrics.conditions import generate_condition_payloads
from aes.rubrics.errors import RubricValidationError
from aes.scoring import (
    AmbiguousRequestError,
    BackoffPolicy,
    ConfigurationMismatchError,
    CorruptedArtifactError,
    CorruptedCheckpointError,
    MissingCheckpointError,
    ScoringInterruptedError,
    ScoringOrchestrator,
    ScoringResultStore,
    build_scoring_configuration,
    build_scoring_request_identity,
    score_response,
)
from scoring_test_utils import (
    build_scoring_context,
    make_request,
    valid_response,
)


@pytest.fixture
def context(tmp_path: Path) -> dict[str, Any]:
    return build_scoring_context(tmp_path / "rubric")


def _orchestrator(
    tmp_path: Path,
    context: dict[str, Any],
    script: list[Any],
    **kwargs: Any,
) -> tuple[ScoringOrchestrator, ScriptedMockBackend, list[float]]:
    backend = ScriptedMockBackend(script)
    store = ScoringResultStore(tmp_path / "private-store")
    sleeps: list[float] = []
    orchestrator = ScoringOrchestrator(
        backend,
        store,
        sleep_fn=sleeps.append,
        backoff=kwargs.pop(
            "backoff", BackoffPolicy(base_seconds=0.0, max_seconds=0.0)
        ),
        **kwargs,
    )
    return orchestrator, backend, sleeps


def test_end_to_end_all_three_conditions_common_workflow_and_private_storage(
    tmp_path: Path, context: dict[str, Any]
) -> None:
    essay_canary = "CANARY_STUDENT_ESSAY_TEXT_91f2"
    essay = context["essay"] + " " + essay_canary
    response = valid_response(essay)
    script = [
        success_response(response, input_tokens=11, output_tokens=22, latency_seconds=0.01),
        success_response(response, input_tokens=12, output_tokens=23, latency_seconds=0.02),
        success_response(response, input_tokens=13, output_tokens=24, latency_seconds=0.03),
    ]
    backend = ScriptedMockBackend(script)
    store = ScoringResultStore.for_project(
        __import__("aes.config", fromlist=["get_paths"]).get_paths(
            root=tmp_path / "project"
        )
    )
    orchestrator = ScoringOrchestrator(
        backend,
        store,
        sleep_fn=lambda _: None,
    )
    executions = []
    for index, condition in enumerate(("full", "names", "shuffled")):
        request = make_request(
            context,
            condition=condition,
            essay_id=f"SYNTHETIC-ESSAY-ID-{index}",
            essay_text=essay,
        )
        execution = orchestrator.execute(request)
        assert execution.completed is True
        assert execution.status == "completed"
        assert execution.backend_call_count == 1
        assert execution.transport_retry_count == 0
        assert execution.regeneration_count == 0
        assert execution.selected_result is not None
        assert execution.selected_result.all_scores_available is True
        assert execution.selected_result.scores() == {
            "Cohesion": 1.0,
            "Syntax": 1.5,
            "Vocabulary": 2.0,
            "Phraseology": 2.5,
            "Grammar": 3.0,
            "Conventions": 3.5,
        }
        assert execution.identity.condition == condition
        assert execution.identity.essay_id == f"SYNTHETIC-ESSAY-ID-{index}"
        assert execution.identity.scoring_configuration_sha256 == (
            context["configuration"].configuration_sha256
        )
        assert execution.identity.generation_config_sha256 == (
            GenerationConfig().configuration_sha256()
        )
        executions.append(execution)

        # Private artifacts contain raw response, request identity and metadata.
        request_id = execution.request_id
        assert (store.root / request_id).is_dir()
        stored_request = store.load_request(request_id)
        assert stored_request["identity"]["request_id"] == request_id
        assert stored_request["configuration_sha256"] == (
            context["configuration"].configuration_sha256
        )
        attempts = store.load_attempts(request_id)
        assert len(attempts) == 1
        assert attempts[0]["backend_response"]["raw_text"] == response
        assert attempts[0]["backend_response"]["input_tokens"] == 11 + index
        assert attempts[0]["scoring_result"]["all_scores_available"] is True
        stored_result = store.load_result(request_id)
        assert stored_result["result"]["eligible_for_selection"] is True
        checkpoint = store.verify_checkpoint_integrity(request_id)
        assert checkpoint["status"] == "completed"
        assert checkpoint["selected_attempt"] == 1

        # Public views contain aggregate statistics only.
        public = execution.to_public_dict()
        public_text = json.dumps(public, sort_keys=True)
        for secret in (
            essay_canary,
            f"SYNTHETIC-ESSAY-ID-{index}",
            response,
            "practice improves writing",
        ):
            assert secret not in public_text
        summary_text = json.dumps(store.public_summary(request_id), sort_keys=True)
        assert essay_canary not in summary_text
        assert response not in summary_text

    # Conditions differ in request identity and rendered payload, not workflow.
    identities = [execution.request_id for execution in executions]
    assert len(set(identities)) == 3
    prompt_payload_hashes = {
        execution.identity.prompt_sha256 for execution in executions
    }
    assert len(prompt_payload_hashes) == 3
    assert len(backend.requests) == 3
    for request, execution in zip(backend.requests, executions):
        assert len(request.messages) == 2
        assert [message.role for message in request.messages] == ["system", "user"]
        assert request.messages_sha256() == execution.identity.prompt_sha256
        for content in (request.messages[0].content, request.messages[1].content):
            assert essay_canary in content or message_is_system(content)
            assert "SYNTHETIC-ESSAY-ID" not in content
            assert "synthetic/model-a" not in content

    # Scorer request carries no label, demographic or raw-rater fields.
    field_names = set(make_request(context).__dataclass_fields__)
    for forbidden in (
        "gold",
        "gold_score",
        "label",
        "labels",
        "demographics",
        "gender",
        "rater",
        "rater_1",
        "rater_2",
        "Overall",
    ):
        assert forbidden not in field_names


def message_is_system(content: str) -> bool:
    return content.startswith("You are assessing English learner writing.")


def test_verification_failures_block_backend_and_create_no_store_state(
    tmp_path: Path, context: dict[str, Any]
) -> None:
    orchestrator, backend, sleeps = _orchestrator(tmp_path, context, [])
    # Modified condition payload fails expected/actual hash verification.
    tampered = copy.deepcopy(context["payloads"]["full"])
    tampered["criteria"][0]["descriptors"]["3"] += " tampered"
    request = make_request(context, rubric_payload=tampered)
    with pytest.raises(RubricValidationError, match="SHA-256|mismatch|does not match"):
        orchestrator.execute(request)
    assert backend.call_count == 0
    assert orchestrator.store.list_request_ids() == []

    # Wrong condition payload substitution fails closed.
    request = make_request(
        context, condition="full", rubric_payload=context["payloads"]["shuffled"]
    )
    with pytest.raises(RubricValidationError):
        orchestrator.execute(request)
    assert backend.call_count == 0

    # Drifted scoring configuration identity fails validation.
    drifted = dataclasses.replace(
        context["configuration"], configuration_sha256="0" * 64
    )
    request = make_request(context, configuration=drifted)
    with pytest.raises(RubricValidationError):
        orchestrator.execute(request)
    assert backend.call_count == 0
    assert sleeps == []


def test_auxiliary_failures_alone_selected_first_attempt_without_regeneration(
    tmp_path: Path, context: dict[str, Any]
) -> None:
    auxiliary_response = valid_response(
        context["essay"],
        overrides={
            "Cohesion": {"confidence": 2.0},
            "Syntax": {"justification": "   "},
            "Vocabulary": {"quotes": []},
        },
    )
    second_valid = valid_response(context["essay"])
    orchestrator, backend, sleeps = _orchestrator(
        tmp_path, context, [success_response(auxiliary_response), success_response(second_valid)]
    )
    execution = orchestrator.execute(make_request(context))
    assert execution.completed is True
    assert execution.backend_call_count == 1
    assert execution.transport_retry_count == 0
    assert execution.regeneration_count == 0
    assert len(execution.attempts) == 1
    assert execution.selected_result is not None
    assert execution.selected_result.all_scores_available is True
    assert execution.selected_result.all_auxiliary_fields_valid is False
    assert execution.selected_result.eligible_for_selection is True
    assert execution.selected_result.attempt == 1
    assert backend.remaining == 1
    assert sleeps == []
    assert orchestrator.store.load_checkpoint(execution.request_id)["selected_attempt"] == 1


def test_regeneration_uses_identical_prompt_and_retains_partial_first_attempt(
    tmp_path: Path, context: dict[str, Any]
) -> None:
    first = valid_response(
        context["essay"], overrides={"Cohesion": {"score": 3.25}}
    )
    second = valid_response(context["essay"])
    orchestrator, backend, _ = _orchestrator(
        tmp_path,
        context,
        [success_response(first), success_response(second)],
    )
    execution = orchestrator.execute(make_request(context))
    assert execution.completed is True
    assert execution.backend_call_count == 2
    assert execution.transport_retry_count == 0
    assert execution.regeneration_count == 1
    assert len(execution.attempts) == 2
    assert execution.selection is not None
    assert execution.selection.recovered is True
    assert execution.selection.selected_attempt_number == 2
    assert execution.selected_result is not None
    assert execution.selected_result.attempt == 2
    assert execution.selected_result.scores() == {
        "Cohesion": 1.0,
        "Syntax": 1.5,
        "Vocabulary": 2.0,
        "Phraseology": 2.5,
        "Grammar": 3.0,
        "Conventions": 3.5,
    }
    # First attempt partial scores preserved, never combined with second.
    stored_attempts = orchestrator.store.load_attempts(execution.request_id)
    assert len(stored_attempts) == 2
    first_stored = stored_attempts[0]["scoring_result"]
    assert first_stored["criteria"]["Cohesion"]["score"] is None
    assert first_stored["criteria"]["Cohesion"]["score_available"] is False
    assert first_stored["criteria"]["Syntax"]["score"] == 1.5
    assert stored_attempts[0]["backend_response"]["raw_text"] == first
    assert stored_attempts[1]["backend_response"]["raw_text"] == second
    assert stored_attempts[0]["is_regeneration"] is False
    assert stored_attempts[1]["is_regeneration"] is True
    # Identical prompt, model, revision and effective generation configuration.
    assert backend.requests[0] == backend.requests[1]
    assert backend.requests[0].messages == backend.requests[1].messages
    assert backend.requests[0].model == backend.requests[1].model
    assert backend.requests[0].generation == backend.requests[1].generation
    assert backend.requests[0].messages_sha256() == execution.identity.prompt_sha256


def test_regeneration_limit_one_preserves_failed_attempts_and_failed_resume_is_noop(
    tmp_path: Path, context: dict[str, Any]
) -> None:
    first = "{broken json"
    second = valid_response(
        context["essay"], overrides={"Cohesion": {"score": 3.25}}
    )
    third_valid = valid_response(context["essay"])
    orchestrator, backend, _ = _orchestrator(
        tmp_path,
        context,
        [
            success_response(first),
            success_response(second),
            success_response(third_valid),
        ],
    )
    request = make_request(context)
    execution = orchestrator.execute(request)
    assert execution.completed is False
    assert execution.status == "failed"
    assert execution.backend_call_count == 2
    assert execution.regeneration_count == 1
    assert execution.transport_retry_count == 0
    assert len(execution.attempts) == 2
    assert backend.remaining == 1
    assert execution.selected_result is None
    assert execution.terminal_failure is not None
    stored_attempts = orchestrator.store.load_attempts(execution.request_id)
    assert len(stored_attempts) == 2
    assert stored_attempts[0]["backend_response"]["raw_text"] == first
    assert stored_attempts[1]["backend_response"]["raw_text"] == second

    # Failed request is terminal on re-entry: no duplicate execution.
    again = orchestrator.execute(request)
    assert again.completed is False
    assert again.resumed is True
    assert backend.call_count == 2
    assert len(orchestrator.store.load_attempts(execution.request_id)) == 2


def test_transport_retry_limits_backoff_and_transport_failure_classification(
    tmp_path: Path, context: dict[str, Any]
) -> None:
    valid = valid_response(context["essay"])
    policy = BackoffPolicy(base_seconds=0.1, factor=2.0, max_seconds=0.15)
    orchestrator, backend, sleeps = _orchestrator(
        tmp_path,
        context,
        [
            transient_failure("timeout", "Timed out"),
            transient_failure("rate_limited", "Rate limited"),
            success_response(valid),
        ],
        backoff=policy,
    )
    execution = orchestrator.execute(make_request(context))
    assert execution.completed is True
    assert execution.backend_call_count == 3
    assert execution.transport_retry_count == 2
    assert execution.regeneration_count == 0
    assert len(execution.attempts) == 3
    assert execution.selected_attempt_number == 3
    assert execution.selected_result is not None
    assert execution.selected_result.attempt == 1
    assert sleeps == [0.1, 0.15]
    assert [attempt.is_transport_retry for attempt in execution.attempts] == [
        False,
        True,
        True,
    ]
    assert backend.requests[0] == backend.requests[1] == backend.requests[2]

    # Exhausted transient failures stop at exactly two retries.
    orchestrator2, backend2, sleeps2 = _orchestrator(
        tmp_path / "case2",
        context,
        [
            transient_failure("timeout", "Timed out"),
            transient_failure("timeout", "Timed out"),
            transient_failure("timeout", "Timed out"),
            success_response(valid),
        ],
    )
    failed = orchestrator2.execute(make_request(context))
    assert failed.completed is False
    assert failed.transport_retry_count == 2
    assert failed.backend_call_count == 3
    assert len(failed.attempts) == 3
    assert backend2.call_count == 3
    assert backend2.remaining == 1
    assert failed.terminal_failure is not None
    assert failed.terminal_failure.kind.value == "transient"
    assert orchestrator2.sleep_calls == [0.0, 0.0]

    # Permanent failure: no transport retry.
    orchestrator3, backend3, sleeps3 = _orchestrator(
        tmp_path / "case3",
        context,
        [permanent_failure("auth_error", "Denied"), success_response(valid)],
    )
    permanent = orchestrator3.execute(make_request(context))
    assert permanent.completed is False
    assert permanent.backend_call_count == 1
    assert permanent.transport_retry_count == 0
    assert permanent.terminal_failure.kind.value == "permanent"
    assert backend3.remaining == 1
    assert sleeps3 == []

    # Resource failure: explicit, no retry and no substitution.
    orchestrator4, backend4, sleeps4 = _orchestrator(
        tmp_path / "case4",
        context,
        [resource_failure("oom", "Out of memory"), success_response(valid)],
    )
    resource = orchestrator4.execute(make_request(context))
    assert resource.completed is False
    assert resource.backend_call_count == 1
    assert resource.transport_retry_count == 0
    assert resource.terminal_failure.kind.value == "resource"
    assert resource.to_public_dict()["terminal_failure"] == {
        "kind": "resource",
        "code": "oom",
    }
    assert backend4.remaining == 1
    assert sleeps4 == []


def test_transport_retry_and_regeneration_counters_are_separate(
    tmp_path: Path, context: dict[str, Any]
) -> None:
    invalid = valid_response(
        context["essay"], overrides={"Cohesion": {"score": 8.0}}
    )
    valid = valid_response(context["essay"])
    orchestrator, backend, sleeps = _orchestrator(
        tmp_path,
        context,
        [
            transient_failure("timeout", "Timed out"),
            success_response(invalid),
            success_response(valid),
        ],
        backoff=BackoffPolicy(base_seconds=0.25, max_seconds=0.25),
    )
    execution = orchestrator.execute(make_request(context))
    assert execution.completed is True
    assert execution.backend_call_count == 3
    assert execution.transport_retry_count == 1
    assert execution.regeneration_count == 1
    assert sleeps == [0.25]
    assert [
        (
            attempt.attempt_number,
            attempt.generation_attempt,
            attempt.is_transport_retry,
            attempt.is_regeneration,
        )
        for attempt in execution.attempts
    ] == [
        (1, 1, False, False),
        (2, 1, True, False),
        (3, 2, False, True),
    ]
    assert execution.selected_result is not None
    assert execution.selected_result.attempt == 2
    assert execution.selected_attempt_number == 3
    assert len({request.messages_sha256() for request in backend.requests}) == 1
    assert all(request == backend.requests[0] for request in backend.requests)


def test_truncation_is_unusable_and_gets_only_one_regeneration(
    tmp_path: Path, context: dict[str, Any]
) -> None:
    valid = valid_response(context["essay"])
    orchestrator, backend, _ = _orchestrator(
        tmp_path / "success",
        context,
        [
            truncation_response('{"criteria": {"Cohesion":'),
            success_response(valid),
        ],
    )
    execution = orchestrator.execute(make_request(context))
    assert execution.completed is True
    assert execution.backend_call_count == 2
    assert execution.regeneration_count == 1
    first_result = execution.attempts[0].scoring_result
    assert first_result is not None
    assert any(
        failure.category.value == "truncation"
        for failure in first_result.all_failures
    )
    assert first_result.eligible_for_selection is False
    assert execution.selected_result is not None
    assert execution.selected_result.attempt == 2
    assert backend.requests[0] == backend.requests[1]

    orchestrator2, backend2, _ = _orchestrator(
        tmp_path / "failure",
        context,
        [
            truncation_response('{"criteria": {'),
            truncation_response('{"criteria": {'),
            success_response(valid),
        ],
    )
    failed = orchestrator2.execute(make_request(context))
    assert failed.completed is False
    assert failed.backend_call_count == 2
    assert failed.regeneration_count == 1
    assert backend2.remaining == 1


def test_request_identity_components_produce_distinct_identities(
    tmp_path: Path, context: dict[str, Any]
) -> None:
    base_model = ModelIdentity("synthetic/model-a", "rev-0001")
    base_generation = GenerationConfig()
    base_messages = build_prompt(
        essay_text=context["essay"],
        writing_prompt=context["prompt"],
        condition="full",
        rubric_payload=context["payloads"]["full"],
    ).messages
    base_identity = build_scoring_request_identity(
        dataset_version="ellipse-synthetic-v1",
        essay_id="ESSAY-001",
        essay_text=context["essay"],
        model=base_model,
        condition="full",
        repeat=1,
        configuration=context["configuration"],
        generation=base_generation,
        prompt_messages=base_messages,
    )
    assert base_identity.request_id == base_identity.expected_request_id()
    assert build_scoring_request_identity(
        dataset_version="ellipse-synthetic-v1",
        essay_id="ESSAY-001",
        essay_text=context["essay"],
        model=base_model,
        condition="full",
        repeat=1,
        configuration=context["configuration"],
        generation=base_generation,
        prompt_messages=base_messages,
    ).request_id == base_identity.request_id

    variants: dict[str, str] = {}
    variants["dataset_version"] = build_scoring_request_identity(
        dataset_version="ellipse-synthetic-v2",
        essay_id="ESSAY-001",
        essay_text=context["essay"],
        model=base_model,
        condition="full",
        repeat=1,
        configuration=context["configuration"],
        generation=base_generation,
        prompt_messages=base_messages,
    ).request_id
    variants["essay_id"] = build_scoring_request_identity(
        dataset_version="ellipse-synthetic-v1",
        essay_id="ESSAY-002",
        essay_text=context["essay"],
        model=base_model,
        condition="full",
        repeat=1,
        configuration=context["configuration"],
        generation=base_generation,
        prompt_messages=base_messages,
    ).request_id
    variants["essay_text"] = build_scoring_request_identity(
        dataset_version="ellipse-synthetic-v1",
        essay_id="ESSAY-001",
        essay_text=context["essay"] + " extra",
        model=base_model,
        condition="full",
        repeat=1,
        configuration=context["configuration"],
        generation=base_generation,
        prompt_messages=base_messages,
    ).request_id
    variants["model_id"] = build_scoring_request_identity(
        dataset_version="ellipse-synthetic-v1",
        essay_id="ESSAY-001",
        essay_text=context["essay"],
        model=ModelIdentity("synthetic/model-b", "rev-0001"),
        condition="full",
        repeat=1,
        configuration=context["configuration"],
        generation=base_generation,
        prompt_messages=base_messages,
    ).request_id
    variants["model_revision"] = build_scoring_request_identity(
        dataset_version="ellipse-synthetic-v1",
        essay_id="ESSAY-001",
        essay_text=context["essay"],
        model=ModelIdentity("synthetic/model-a", "rev-0002"),
        condition="full",
        repeat=1,
        configuration=context["configuration"],
        generation=base_generation,
        prompt_messages=base_messages,
    ).request_id
    names_messages = build_prompt(
        essay_text=context["essay"],
        writing_prompt=context["prompt"],
        condition="names",
        rubric_payload=context["payloads"]["names"],
    ).messages
    variants["condition"] = build_scoring_request_identity(
        dataset_version="ellipse-synthetic-v1",
        essay_id="ESSAY-001",
        essay_text=context["essay"],
        model=base_model,
        condition="names",
        repeat=1,
        configuration=context["configuration"],
        generation=base_generation,
        prompt_messages=names_messages,
    ).request_id
    variants["repeat"] = build_scoring_request_identity(
        dataset_version="ellipse-synthetic-v1",
        essay_id="ESSAY-001",
        essay_text=context["essay"],
        model=base_model,
        condition="full",
        repeat=2,
        configuration=context["configuration"],
        generation=base_generation,
        prompt_messages=base_messages,
    ).request_id
    variants["generation"] = build_scoring_request_identity(
        dataset_version="ellipse-synthetic-v1",
        essay_id="ESSAY-001",
        essay_text=context["essay"],
        model=base_model,
        condition="full",
        repeat=1,
        configuration=context["configuration"],
        generation=GenerationConfig(max_new_tokens=512),
        prompt_messages=base_messages,
    ).request_id
    variants["prompt"] = build_scoring_request_identity(
        dataset_version="ellipse-synthetic-v1",
        essay_id="ESSAY-001",
        essay_text=context["essay"],
        model=base_model,
        condition="full",
        repeat=1,
        configuration=context["configuration"],
        generation=base_generation,
        prompt_messages=[
            base_messages[0],
            {"role": "user", "content": base_messages[1]["content"] + " changed"},
        ],
    ).request_id
    alt_rubric = copy.deepcopy(context["rubric"])
    alt_rubric["descriptors"]["Cohesion"]["3"] += " alternate"
    alt_payloads = generate_condition_payloads(
        alt_rubric, mapping=context["mapping"]
    )
    alt_configuration = build_scoring_configuration(
        alt_rubric,
        alt_payloads,
        mapping=context["mapping"],
        expected_canonical_rubric_sha256=canonical_json_sha256(alt_rubric),
        expected_condition_payload_sha256={
            condition: canonical_json_sha256(alt_payloads[condition])
            for condition in ("full", "names", "shuffled")
        },
    )
    variants["configuration"] = build_scoring_request_identity(
        dataset_version="ellipse-synthetic-v1",
        essay_id="ESSAY-001",
        essay_text=context["essay"],
        model=base_model,
        condition="full",
        repeat=1,
        configuration=alt_configuration,
        generation=base_generation,
        prompt_messages=base_messages,
    ).request_id

    all_ids = [base_identity.request_id, *variants.values()]
    assert len(set(all_ids)) == len(all_ids)
    assert base_identity.verify() is None
    tampered = dataclasses.replace(base_identity, essay_id="MEDDLED")
    with pytest.raises(ValueError, match="hash mismatch"):
        tampered.verify()


def test_interrupted_inflight_is_ambiguous_and_explicit_restart_preserves_marker(
    tmp_path: Path, context: dict[str, Any]
) -> None:
    valid = valid_response(context["essay"])
    orchestrator, backend, _ = _orchestrator(
        tmp_path,
        context,
        [RuntimeError("simulated drop after external call"), success_response(valid)],
    )
    request = make_request(context)
    with pytest.raises(ScoringInterruptedError):
        orchestrator.execute(request)
    assert backend.call_count == 1
    request_id = orchestrator.store.list_request_ids()[0]
    assert orchestrator.store.load_inflight(request_id) is not None
    assert orchestrator.store.load_checkpoint(request_id)["status"] == "interrupted"
    assert orchestrator.store.load_attempts(request_id) == []

    # Default recovery refuses to guess whether external inference completed.
    with pytest.raises(AmbiguousRequestError):
        orchestrator.execute(request)
    assert backend.call_count == 1
    assert orchestrator.store.load_inflight(request_id) is not None

    # Explicit restart archives the ambiguous marker and re-executes.
    execution = orchestrator.execute(request, allow_ambiguous_restart=True)
    assert execution.completed is True
    assert execution.resumed is True
    assert execution.ambiguous_restart is True
    assert backend.call_count == 2
    assert len(orchestrator.store.load_archived_inflight(request_id)) == 1
    checkpoint = orchestrator.store.verify_checkpoint_integrity(request_id)
    assert checkpoint["ambiguous_restart_count"] == 1
    assert checkpoint["completed"] is True
    assert len(orchestrator.store.load_attempts(request_id)) == 1


def test_resume_incomplete_workflow_and_completed_idempotency(
    tmp_path: Path, context: dict[str, Any]
) -> None:
    invalid = valid_response(
        context["essay"], overrides={"Cohesion": {"score": 3.25}}
    )
    valid = valid_response(context["essay"])
    orchestrator, backend, _ = _orchestrator(
        tmp_path,
        context,
        [success_response(valid)],
    )
    request = make_request(context)
    # Simulate a crash after attempt 1 was persisted and before the
    # regeneration inflight marker was written.
    _, built_prompt, _, manifest = orchestrator._prepare(request)
    identity = build_scoring_request_identity(
        dataset_version=request.dataset_version,
        essay_id=request.essay_id,
        essay_text=request.essay_text,
        model=request.model,
        condition=request.condition,
        repeat=request.repeat,
        configuration=request.configuration,
        generation=request.generation,
        prompt_messages=built_prompt.messages,
    )
    request_id = identity.request_id
    store = orchestrator.store
    store.initialize_request(identity, manifest)
    store.write_checkpoint(
        request_id,
        {
            "schema_version": "aes.scoring_checkpoint.v1",
            "request_id": request_id,
            "status": "in_progress",
            "completed": False,
            "selected_attempt": None,
            "selected_generation_attempt": None,
            "backend_call_count": 1,
            "transport_retry_count": 0,
            "regeneration_count": 0,
            "attempt_count": 1,
            "run_start_attempt_number": 1,
            "ambiguous_restart_count": 0,
            "last_generation_attempt": 1,
        },
    )
    first_result = score_response(
        response_text=invalid,
        essay_text=context["essay"],
        condition="full",
        rubric_payload=context["payloads"]["full"],
        configuration=context["configuration"],
        attempt=1,
    )
    store.write_attempt(
        request_id,
        1,
        {
            "attempt_number": 1,
            "generation_attempt": 1,
            "is_transport_retry": False,
            "is_regeneration": False,
            "backend_response": success_response(invalid).to_private_dict(),
            "scoring_result": first_result.to_private_dict(),
        },
    )
    assert store.load_inflight(request_id) is None

    execution = orchestrator.execute(request)
    assert execution.completed is True
    assert execution.resumed is True
    assert execution.ambiguous_restart is False
    assert backend.call_count == 1
    assert len(execution.attempts) == 2
    assert execution.attempts[0].scoring_result is not None
    assert execution.attempts[0].scoring_result.eligible_for_selection is False
    assert execution.selected_result is not None
    assert execution.selected_result.attempt == 2
    assert execution.regeneration_count == 1
    assert backend.requests[0].messages_sha256() == execution.identity.prompt_sha256

    # Completed requests are never re-executed.
    backend3 = ScriptedMockBackend([])
    orchestrator3 = ScoringOrchestrator(
        backend3,
        orchestrator.store,
        sleep_fn=lambda _: None,
    )
    repeated = orchestrator3.execute(request)
    assert repeated.completed is True
    assert repeated.resumed is True
    assert backend3.call_count == 0
    assert repeated.selected_result is not None
    assert repeated.selected_result.scores() == execution.selected_result.scores()
    assert len(orchestrator.store.load_attempts(request_id)) == 2


def test_resume_reconciles_attempt_persisted_before_checkpoint_update(
    tmp_path: Path, context: dict[str, Any]
) -> None:
    valid = valid_response(context["essay"])
    orchestrator, backend, _ = _orchestrator(
        tmp_path, context, [success_response(valid)]
    )
    request = make_request(context)
    # Build valid persisted state manually: attempt 1 exists, checkpoint lags,
    # and inflight marker names the already-persisted attempt.
    _, built_prompt, _, manifest = orchestrator._prepare(request)
    identity = build_scoring_request_identity(
        dataset_version=request.dataset_version,
        essay_id=request.essay_id,
        essay_text=request.essay_text,
        model=request.model,
        condition=request.condition,
        repeat=request.repeat,
        configuration=request.configuration,
        generation=request.generation,
        prompt_messages=built_prompt.messages,
    )
    store = orchestrator.store
    store.initialize_request(identity, manifest)
    store.write_checkpoint(
        identity.request_id,
        {
            "schema_version": "aes.scoring_checkpoint.v1",
            "request_id": identity.request_id,
            "status": "in_progress",
            "completed": False,
            "selected_attempt": None,
            "selected_generation_attempt": None,
            "backend_call_count": 0,
            "transport_retry_count": 0,
            "regeneration_count": 0,
            "attempt_count": 0,
            "run_start_attempt_number": 1,
            "ambiguous_restart_count": 0,
            "last_generation_attempt": 0,
        },
    )
    scoring_result = score_response(
        response_text=valid,
        essay_text=context["essay"],
        condition="full",
        rubric_payload=context["payloads"]["full"],
        configuration=context["configuration"],
    )
    store.write_attempt(
        identity.request_id,
        1,
        {
            "attempt_number": 1,
            "generation_attempt": 1,
            "is_transport_retry": False,
            "is_regeneration": False,
            "backend_response": success_response(valid).to_private_dict(),
            "scoring_result": scoring_result.to_private_dict(),
        },
    )
    store.write_inflight(
        identity.request_id,
        {"attempt_number": 1, "generation_attempt": 1},
    )
    execution = orchestrator.execute(request)
    assert execution.completed is True
    assert execution.resumed is True
    assert backend.call_count == 0
    assert execution.selected_result is not None
    assert execution.selected_result.attempt == 1
    assert store.load_inflight(identity.request_id) is None
    assert store.verify_checkpoint_integrity(identity.request_id)["completed"] is True


def test_configuration_mismatch_corrupted_and_missing_checkpoint_rejection(
    tmp_path: Path, context: dict[str, Any]
) -> None:
    orchestrator, backend, _ = _orchestrator(tmp_path, context, [])
    request = make_request(context)
    identity, _, _, manifest = orchestrator._prepare(request)
    store = orchestrator.store

    # Stored manifest disagrees with the resumed request configuration.
    bad_manifest = dict(manifest)
    bad_manifest["configuration_sha256"] = "0" * 64
    store.initialize_request(identity, bad_manifest)
    with pytest.raises(ConfigurationMismatchError):
        orchestrator.execute(request)
    assert backend.call_count == 0

    # Reset request manifest correctly, then omit checkpoint.
    other = ScoringResultStore(tmp_path / "other-store")
    other.initialize_request(identity, manifest)
    orchestrator_other = ScoringOrchestrator(
        backend, other, sleep_fn=lambda _: None
    )
    with pytest.raises(MissingCheckpointError):
        orchestrator_other.execute(request)
    assert backend.call_count == 0

    # Corrupt the checkpoint payload.
    other.write_checkpoint(
        identity.request_id,
        {
            "schema_version": "aes.scoring_checkpoint.v1",
            "request_id": identity.request_id,
            "status": "in_progress",
            "completed": False,
            "selected_attempt": None,
            "selected_generation_attempt": None,
            "backend_call_count": 0,
            "transport_retry_count": 0,
            "regeneration_count": 0,
            "attempt_count": 0,
            "run_start_attempt_number": 1,
            "ambiguous_restart_count": 0,
            "last_generation_attempt": 0,
        },
    )
    checkpoint_path = other._request_dir(identity.request_id) / "checkpoint.json"
    checkpoint_path.write_text(
        checkpoint_path.read_text(encoding="utf-8").replace(
            '"backend_call_count": 0', '"backend_call_count": 77'
        ),
        encoding="utf-8",
    )
    with pytest.raises(CorruptedArtifactError):
        orchestrator_other.execute(request)

    # Corrupted attempt referenced by an otherwise valid checkpoint.
    third = ScoringResultStore(tmp_path / "third-store")
    third.initialize_request(identity, manifest)
    third.write_checkpoint(
        identity.request_id,
        {
            "schema_version": "aes.scoring_checkpoint.v1",
            "request_id": identity.request_id,
            "status": "in_progress",
            "completed": False,
            "selected_attempt": None,
            "selected_generation_attempt": None,
            "backend_call_count": 0,
            "transport_retry_count": 0,
            "regeneration_count": 0,
            "attempt_count": 1,
            "run_start_attempt_number": 1,
            "ambiguous_restart_count": 0,
            "last_generation_attempt": 0,
        },
    )
    orchestrator_third = ScoringOrchestrator(
        backend, third, sleep_fn=lambda _: None
    )
    with pytest.raises(CorruptedCheckpointError, match="attempt_count"):
        orchestrator_third.execute(request)


def test_privacy_canary_in_response_and_essay_never_reaches_public_views(
    tmp_path: Path, context: dict[str, Any]
) -> None:
    essay_canary = "PRIVATE_ESSAY_CANARY_a81c"
    key_canary = "GENERATED_KEY_CANARY_c92f"
    value_canary = "GENERATED_VALUE_CANARY_7d13"
    essay = context["essay"] + " " + essay_canary
    response = valid_response(essay)
    # Add forbidden extra keys carrying canaries; regeneration succeeds.
    bad_payload = json.loads(response)
    bad_payload["criteria"]["Cohesion"][key_canary] = value_canary
    bad_payload[key_canary] = value_canary
    bad_response = json.dumps(bad_payload, ensure_ascii=False)
    orchestrator, backend, _ = _orchestrator(
        tmp_path,
        context,
        [success_response(bad_response), success_response(valid_response(essay))],
    )
    execution = orchestrator.execute(make_request(context, essay_text=essay))
    assert execution.completed is True
    assert execution.regeneration_count == 1
    public_text = json.dumps(execution.to_public_dict(), sort_keys=True)
    for canary in (essay_canary, key_canary, value_canary):
        assert canary not in public_text
    summary_text = json.dumps(
        orchestrator.store.public_summary(execution.request_id), sort_keys=True
    )
    for canary in (essay_canary, key_canary, value_canary):
        assert canary not in summary_text
    private_text = json.dumps(
        execution.to_private_dict(), ensure_ascii=False, sort_keys=True
    )
    assert essay_canary in private_text
    assert key_canary in private_text
    assert value_canary in private_text


def test_backoff_policy_bounds_validation_and_injected_callable(
    tmp_path: Path, context: dict[str, Any]
) -> None:
    policy = BackoffPolicy(base_seconds=0.1, factor=2.0, max_seconds=0.15)
    assert policy.delay(1) == 0.1
    assert policy.delay(2) == 0.15
    assert policy.delay(100) == 0.15
    with pytest.raises(ValueError):
        policy.delay(0)
    with pytest.raises(ValueError):
        BackoffPolicy(base_seconds=-0.1)
    with pytest.raises(ValueError):
        BackoffPolicy(base_seconds=float("inf"))
    with pytest.raises(ValueError):
        BackoffPolicy(factor=0.5)
    with pytest.raises(ValueError):
        BackoffPolicy(max_seconds=float("nan"))

    valid = valid_response(context["essay"])
    orchestrator, backend, sleeps = _orchestrator(
        tmp_path,
        context,
        [
            transient_failure("timeout", "Timed out"),
            transient_failure("rate_limited", "Rate limited"),
            success_response(valid),
        ],
        backoff=lambda retry_number: 0.05 * retry_number,
    )
    execution = orchestrator.execute(make_request(context))
    assert execution.completed is True
    assert sleeps == [0.05, 0.10]
    assert orchestrator.sleep_calls == [0.05, 0.10]

    with pytest.raises(ValueError):
        ScoringOrchestrator(
            backend, orchestrator.store, max_transport_retries=3
        )
    with pytest.raises(ValueError):
        ScoringOrchestrator(
            backend, orchestrator.store, max_regenerations=2
        )

    bad_backoff, _, _ = _orchestrator(
        tmp_path / "bad-backoff",
        context,
        [transient_failure("timeout", "Timed out"), success_response(valid)],
        backoff=lambda _: -1.0,
    )
    with pytest.raises(ValueError, match="nonnegative"):
        bad_backoff.execute(make_request(context))


def test_transport_retry_after_regeneration_keeps_budgets_separate(
    tmp_path: Path, context: dict[str, Any]
) -> None:
    invalid = valid_response(
        context["essay"], overrides={"Cohesion": {"score": 8.0}}
    )
    valid = valid_response(context["essay"])
    orchestrator, backend, sleeps = _orchestrator(
        tmp_path,
        context,
        [
            success_response(invalid),
            transient_failure("timeout", "Timed out"),
            success_response(valid),
        ],
        backoff=BackoffPolicy(base_seconds=0.2, max_seconds=0.2),
    )
    execution = orchestrator.execute(make_request(context))
    assert execution.completed is True
    assert execution.backend_call_count == 3
    assert execution.transport_retry_count == 1
    assert execution.regeneration_count == 1
    assert sleeps == [0.2]
    assert [
        (
            attempt.attempt_number,
            attempt.generation_attempt,
            attempt.is_transport_retry,
            attempt.is_regeneration,
        )
        for attempt in execution.attempts
    ] == [
        (1, 1, False, False),
        (2, 2, False, True),
        (3, 2, True, False),
    ]
    assert execution.selected_attempt_number == 3
    assert execution.selected_result is not None
    assert execution.selected_result.attempt == 2
    assert len({request.messages_sha256() for request in backend.requests}) == 1
    assert all(request == backend.requests[0] for request in backend.requests)


def test_ambiguous_regeneration_is_not_repeated_beyond_regeneration_limit(
    tmp_path: Path, context: dict[str, Any]
) -> None:
    invalid = valid_response(
        context["essay"], overrides={"Cohesion": {"score": 3.25}}
    )
    orchestrator, backend, _ = _orchestrator(
        tmp_path,
        context,
        [success_response(invalid), RuntimeError("drop during regeneration")],
    )
    request = make_request(context)
    with pytest.raises(ScoringInterruptedError):
        orchestrator.execute(request)
    request_id = orchestrator.store.list_request_ids()[0]
    assert len(orchestrator.store.load_attempts(request_id)) == 1
    checkpoint = orchestrator.store.load_checkpoint(request_id)
    assert checkpoint["status"] == "interrupted"
    assert checkpoint["regeneration_count"] == 1
    assert checkpoint["backend_call_count"] == 2
    inflight = orchestrator.store.load_inflight(request_id)
    assert inflight is not None
    assert inflight["is_regeneration"] is True
    assert inflight["attempt_number"] == 2

    with pytest.raises(AmbiguousRequestError):
        orchestrator.execute(request)
    assert backend.call_count == 2

    backend2 = ScriptedMockBackend([])
    orchestrator2 = ScoringOrchestrator(
        backend2,
        orchestrator.store,
        sleep_fn=lambda _: None,
    )
    execution = orchestrator2.execute(request, allow_ambiguous_restart=True)
    assert execution.completed is False
    assert execution.status == "failed"
    assert execution.ambiguous_restart is True
    assert execution.regeneration_count == 1
    assert execution.backend_call_count == 2
    assert execution.transport_retry_count == 0
    assert len(execution.attempts) == 1
    assert backend2.call_count == 0
    assert len(orchestrator.store.load_archived_inflight(request_id)) == 1
    checkpoint = orchestrator.store.verify_checkpoint_integrity(request_id)
    assert checkpoint["status"] == "failed"
    assert checkpoint["ambiguous_restart_count"] == 1
    assert checkpoint["terminal_failure_code"] == "invalid_score"


def test_ambiguous_transport_retry_preserves_budget_and_archives_marker(
    tmp_path: Path, context: dict[str, Any]
) -> None:
    valid = valid_response(context["essay"])
    orchestrator, backend, sleeps = _orchestrator(
        tmp_path,
        context,
        [
            transient_failure("timeout", "Timed out"),
            RuntimeError("drop during transport retry"),
            success_response(valid),
        ],
        backoff=BackoffPolicy(base_seconds=0.1, max_seconds=0.1),
    )
    request = make_request(context)
    with pytest.raises(ScoringInterruptedError):
        orchestrator.execute(request)
    request_id = orchestrator.store.list_request_ids()[0]
    assert backend.call_count == 2
    assert len(orchestrator.store.load_attempts(request_id)) == 1
    checkpoint = orchestrator.store.load_checkpoint(request_id)
    assert checkpoint["status"] == "interrupted"
    assert checkpoint["transport_retry_count"] == 1
    assert checkpoint["backend_call_count"] == 2
    inflight = orchestrator.store.load_inflight(request_id)
    assert inflight is not None
    assert inflight["is_transport_retry"] is True
    assert inflight["attempt_number"] == 2

    with pytest.raises(AmbiguousRequestError):
        orchestrator.execute(request)
    assert backend.call_count == 2

    execution = orchestrator.execute(request, allow_ambiguous_restart=True)
    assert execution.completed is True
    assert execution.ambiguous_restart is True
    assert execution.backend_call_count == 3
    assert execution.transport_retry_count == 2
    assert execution.regeneration_count == 0
    assert len(execution.attempts) == 2
    assert execution.selected_attempt_number == 2
    assert execution.selected_result is not None
    assert execution.selected_result.attempt == 1
    assert backend.call_count == 3
    assert sleeps == [0.1, 0.1]
    assert len(orchestrator.store.load_archived_inflight(request_id)) == 1
    checkpoint = orchestrator.store.verify_checkpoint_integrity(request_id)
    assert checkpoint["status"] == "completed"
    assert checkpoint["transport_retry_count"] == 2
    assert checkpoint["ambiguous_restart_count"] == 1


def test_corrupted_stored_result_and_checkpoint_config_mismatch_block_execution(
    tmp_path: Path, context: dict[str, Any]
) -> None:
    valid = valid_response(context["essay"])
    orchestrator, backend, _ = _orchestrator(
        tmp_path / "corrupt-result", context, [success_response(valid)]
    )
    request = make_request(context)
    execution = orchestrator.execute(request)
    result_path = (
        orchestrator.store._request_dir(execution.request_id) / "result.json"
    )
    result_path.write_text(
        result_path.read_text(encoding="utf-8").replace(
            '"selected_attempt_number": 1', '"selected_attempt_number": 2'
        ),
        encoding="utf-8",
    )
    backend2 = ScriptedMockBackend([])
    orchestrator2 = ScoringOrchestrator(
        backend2,
        orchestrator.store,
        sleep_fn=lambda _: None,
    )
    with pytest.raises(CorruptedArtifactError):
        orchestrator2.execute(request)
    assert backend2.call_count == 0

    # Checkpoint hashes must agree with the resumed manifest identity.
    mismatch_store = ScoringResultStore(tmp_path / "checkpoint-mismatch")
    identity, _, _, manifest = orchestrator._prepare(request)
    mismatch_store.initialize_request(identity, manifest)
    mismatch_store.write_checkpoint(
        identity.request_id,
        {
            "schema_version": "aes.scoring_checkpoint.v1",
            "request_id": identity.request_id,
            "status": "in_progress",
            "completed": False,
            "selected_attempt": None,
            "selected_generation_attempt": None,
            "backend_call_count": 0,
            "transport_retry_count": 0,
            "regeneration_count": 0,
            "attempt_count": 0,
            "run_start_attempt_number": 1,
            "ambiguous_restart_count": 0,
            "configuration_sha256": "0" * 64,
            "generation_config_sha256": identity.generation_config_sha256,
            "prompt_sha256": identity.prompt_sha256,
            "last_generation_attempt": 0,
        },
    )
    backend3 = ScriptedMockBackend([])
    orchestrator3 = ScoringOrchestrator(
        backend3,
        mismatch_store,
        sleep_fn=lambda _: None,
    )
    with pytest.raises(ConfigurationMismatchError, match="checkpoint"):
        orchestrator3.execute(request)
    assert backend3.call_count == 0
