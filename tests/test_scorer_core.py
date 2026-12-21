"""Synthetic tests for the deterministic T03 scorer core and result schema."""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from aes.canonical_json import canonical_json_text, canonical_json_sha256
from aes.data.schema import CRITERIA
from aes.prompts.templates import prompt_contract_hashes
from aes.rubrics.conditions import (
    OFFICIAL_CONDITION_PAYLOAD_SHA256,
    generate_condition_payloads,
    load_protocol_shuffle_mapping,
)
from aes.rubrics.errors import RubricValidationError
from aes.rubrics.extraction import extract_rubric_from_docx
from aes.scoring import (
    FailureCategory,
    build_scoring_configuration,
    compute_configuration_sha256,
    evaluate_response,
    score_response,
    select_first_eligible_attempt,
    should_retry_attempt,
    validate_scoring_configuration,
)
from rubric_docx import build_synthetic_rubric_docx


@pytest.fixture
def scoring_context(tmp_path: Path) -> dict[str, Any]:
    docx_path = tmp_path / "ELL_Rubrics.docx"
    build_synthetic_rubric_docx(docx_path)
    rubric = extract_rubric_from_docx(
        docx_path,
        expected_sha256=hashlib.sha256(docx_path.read_bytes()).hexdigest(),
    ).rubric
    mapping = load_protocol_shuffle_mapping()
    payloads = generate_condition_payloads(rubric, mapping=mapping)
    configuration = build_scoring_configuration(
        rubric,
        payloads,
        mapping=mapping,
        expected_canonical_rubric_sha256=canonical_json_sha256(rubric),
        expected_condition_payload_sha256={
            condition: canonical_json_sha256(payloads[condition])
            for condition in ("full", "names", "shuffled")
        },
    )
    essay = (
        'Line one with café and em—dash.\n'
        'Line two says "practice improves writing" clearly.'
    )
    return {
        "rubric": rubric,
        "mapping": mapping,
        "payloads": payloads,
        "configuration": configuration,
        "essay": essay,
        "prompt": "Synthetic writing prompt.",
    }


def _valid_criteria(
    essay: str,
    *,
    overrides: dict[str, dict[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    quote = "practice improves writing"
    assert quote in essay
    criteria: dict[str, dict[str, Any]] = {}
    for index, criterion in enumerate(CRITERIA):
        criteria[criterion] = {
            "score": 1.0 + 0.5 * index,
            "confidence": 0.5 + 0.05 * index,
            "justification": f"Criterion-specific synthetic justification for {criterion}.",
            "quotes": [quote],
        }
    for criterion, changes in (overrides or {}).items():
        criteria[criterion].update(changes)
    return criteria


def _response(
    essay: str,
    *,
    overrides: dict[str, dict[str, Any]] | None = None,
) -> str:
    return json.dumps(
        {"criteria": _valid_criteria(essay, overrides=overrides)},
        ensure_ascii=False,
    )


def test_valid_response_has_complete_scores_format_and_evidence(
    scoring_context: dict[str, Any],
) -> None:
    configuration = scoring_context["configuration"]
    result = score_response(
        response_text=_response(scoring_context["essay"]),
        essay_text=scoring_context["essay"],
        condition="full",
        rubric_payload=scoring_context["payloads"]["full"],
        configuration=configuration,
    )
    assert result.parsed
    assert result.top_level_valid
    assert result.all_scores_available
    assert result.all_format_valid
    assert result.all_evidence_valid
    assert result.all_criteria_fully_valid
    assert result.eligible_for_selection
    assert not result.retry_eligible
    assert result.all_failures == ()
    assert result.extraction_method == "raw_json"
    assert result.configuration_sha256 == configuration.configuration_sha256
    assert result.rubric_payload_sha256 == canonical_json_sha256(
        scoring_context["payloads"]["full"]
    )
    assert result.expected_payload_sha256 == result.rubric_payload_sha256
    for criterion, entry in result.criteria.items():
        assert entry.score_available and entry.evidence_valid
        assert entry.quotes == ("practice improves writing",)
        assert entry.quote_checks[0].exact_match is True
        assert entry.quote_checks[0].normalized_match is True
        assert criterion in CRITERIA

    serialized = json.dumps(result.to_dict(), ensure_ascii=False)
    assert "practice improves writing" in serialized
    public = result.to_public_dict()
    public_text = json.dumps(public, ensure_ascii=False)
    assert "practice improves writing" not in public_text
    assert "Criterion-specific synthetic justification" not in public_text
    assert '"justification":' not in public_text
    assert public["all_scores_available"] is True
    assert public["criteria"]["Cohesion"]["exact_quote_count"] == 1


def test_scoring_configuration_identity_includes_rubric_prompt_and_contract_hashes(
    scoring_context: dict[str, Any],
) -> None:
    rubric = scoring_context["rubric"]
    payloads = scoring_context["payloads"]
    configuration = scoring_context["configuration"]
    validate_scoring_configuration(configuration)
    assert configuration.canonical_rubric_sha256 == canonical_json_sha256(rubric)
    expected_contract = prompt_contract_hashes()
    assert configuration.system_instruction_sha256 == expected_contract[
        "system_instruction_sha256"
    ]
    assert configuration.user_message_template_sha256 == expected_contract[
        "user_message_template_sha256"
    ]
    assert configuration.response_specification_sha256 == expected_contract[
        "response_specification_sha256"
    ]
    for condition in ("full", "names", "shuffled"):
        assert configuration.condition_payload_sha256[condition] == (
            canonical_json_sha256(payloads[condition])
        )
    identity = configuration.identity_payload()
    assert identity["canonical_rubric_sha256"] == configuration.canonical_rubric_sha256
    assert identity["condition_payload_sha256"] == dict(
        configuration.condition_payload_sha256
    )
    assert identity["prompt_template_and_contract_sha256"] == {
        "system_instruction_sha256": configuration.system_instruction_sha256,
        "user_message_template_sha256": configuration.user_message_template_sha256,
        "response_specification_sha256": (
            configuration.response_specification_sha256
        ),
    }
    assert configuration.configuration_sha256 == compute_configuration_sha256(
        identity
    )
    assert configuration.to_dict()["configuration_sha256"] == (
        configuration.configuration_sha256
    )

    # Any identity drift is detected by validation.
    drifted = replace(configuration, canonical_rubric_sha256="0" * 64)
    with pytest.raises(RubricValidationError, match="identity SHA-256 mismatch"):
        validate_scoring_configuration(drifted)
    drifted_prompt = replace(configuration, user_message_template_sha256="0" * 64)
    with pytest.raises(RubricValidationError, match="hash drift"):
        validate_scoring_configuration(drifted_prompt)

    # Explicit expected prompt/contract hash mismatches fail construction.
    with pytest.raises(RubricValidationError, match="hash mismatch"):
        build_scoring_configuration(
            rubric,
            payloads,
            expected_system_instruction_sha256="0" * 64,
        )


def test_incorrect_payload_assignment_and_tampering_fail_before_scoring(
    scoring_context: dict[str, Any],
) -> None:
    configuration = scoring_context["configuration"]
    rubric = scoring_context["rubric"]
    payloads = scoring_context["payloads"]
    essay = scoring_context["essay"]
    response = _response(essay)
    base = {
        "response_text": response,
        "essay_text": essay,
        "configuration": configuration,
    }

    # Swapped full/shuffled payloads fail closed at the expected/actual hash check.
    with pytest.raises(RubricValidationError, match="SHA-256 mismatch"):
        score_response(
            **base,
            condition="full",
            rubric_payload=payloads["shuffled"],
        )
    with pytest.raises(RubricValidationError, match="SHA-256 mismatch"):
        score_response(
            **base,
            condition="shuffled",
            rubric_payload=payloads["full"],
        )

    # Modified descriptor blocks are rejected even though the structure is valid.
    modified_full = copy.deepcopy(payloads["full"])
    modified_full["criteria"][0]["descriptors"]["3"] += " tampered"
    with pytest.raises(RubricValidationError, match="SHA-256 mismatch"):
        score_response(
            **base,
            condition="full",
            rubric_payload=modified_full,
        )
    modified_shuffled = copy.deepcopy(payloads["shuffled"])
    modified_shuffled["criteria"][2]["descriptors"]["5"] += " tampered"
    with pytest.raises(RubricValidationError, match="SHA-256 mismatch"):
        score_response(
            **base,
            condition="shuffled",
            rubric_payload=modified_shuffled,
        )

    # Configuration construction rejects expected/actual hash mismatch and
    # non-preregistered mappings.
    with pytest.raises(RubricValidationError, match="payload SHA-256 mismatch"):
        build_scoring_configuration(
            rubric,
            payloads,
            expected_condition_payload_sha256={
                "full": "0" * 64,
                "names": canonical_json_sha256(payloads["names"]),
                "shuffled": canonical_json_sha256(payloads["shuffled"]),
            },
        )
    with pytest.raises(RubricValidationError, match="Canonical rubric SHA-256 mismatch"):
        build_scoring_configuration(
            rubric,
            payloads,
            expected_canonical_rubric_sha256="0" * 64,
        )
    alternate_mapping = {
        "Cohesion": "Syntax",
        "Syntax": "Cohesion",
        "Vocabulary": "Grammar",
        "Phraseology": "Conventions",
        "Grammar": "Vocabulary",
        "Conventions": "Phraseology",
    }
    alternate_payloads = generate_condition_payloads(
        rubric, mapping=alternate_mapping
    )
    with pytest.raises(RubricValidationError, match="preregistered"):
        build_scoring_configuration(
            rubric,
            alternate_payloads,
            mapping=alternate_mapping,
        )
    # Official bindings remain unchanged.
    assert OFFICIAL_CONDITION_PAYLOAD_SHA256["full"] == (
        "9d5344bebdbd6a0caf3ed53a6a3e0f7e01680b885b554911d1b5f8eec432f2d1"
    )


def test_invalid_grid_scores_are_unavailable_not_coerced(
    scoring_context: dict[str, Any],
) -> None:
    configuration = scoring_context["configuration"]
    essay = scoring_context["essay"]
    for bad_score in (3.25, 0.0, 6.0, "3.0", True, None):
        response = _response(
            essay, overrides={"Cohesion": {"score": bad_score}}
        )
        result = score_response(
            response_text=response,
            essay_text=essay,
            condition="full",
            rubric_payload=scoring_context["payloads"]["full"],
            configuration=configuration,
        )
        cohesion = result.criteria["Cohesion"]
        assert cohesion.score is None
        assert cohesion.score_available is False
        assert cohesion.evidence_valid is True
        assert any(
            failure.code.value == "invalid_score"
            for failure in cohesion.failures
        )
        assert result.all_scores_available is False
        assert result.retry_eligible is True
        assert result.eligible_for_selection is False
        assert result.score_failure_count >= 1
        # Other criteria remain available; no imputation from them.
        for criterion in CRITERIA[1:]:
            assert result.criteria[criterion].score_available is True

    # Half-point and integer JSON numbers on the grid are accepted as numbers.
    response = _response(essay, overrides={"Cohesion": {"score": 3}})
    result = score_response(
        response_text=response,
        essay_text=essay,
        condition="full",
        rubric_payload=scoring_context["payloads"]["full"],
        configuration=configuration,
    )
    assert result.criteria["Cohesion"].score == 3.0
    assert result.all_scores_available is True


def test_missing_fields_and_confidence_justification_failures_are_separate(
    scoring_context: dict[str, Any],
) -> None:
    configuration = scoring_context["configuration"]
    essay = scoring_context["essay"]
    base = {
        "essay_text": essay,
        "condition": "full",
        "rubric_payload": scoring_context["payloads"]["full"],
        "configuration": configuration,
    }

    # Missing criterion: that score is unavailable, the other five survive.
    criteria = _valid_criteria(essay)
    del criteria["Grammar"]
    result = score_response(
        response_text=json.dumps({"criteria": criteria}),
        **base,
    )
    assert result.criteria["Grammar"].score_available is False
    assert any(
        failure.code.value == "missing_criterion"
        for failure in result.criteria["Grammar"].failures
    )
    assert result.all_scores_available is False
    assert result.top_level_valid is False
    assert result.retry_eligible is True

    # Missing confidence keeps the valid score but marks auxiliary failure.
    criteria = _valid_criteria(essay)
    del criteria["Syntax"]["confidence"]
    result = score_response(
        response_text=json.dumps({"criteria": criteria}),
        **base,
    )
    syntax = result.criteria["Syntax"]
    assert syntax.score_available is True
    assert syntax.score == 1.5
    assert syntax.confidence is None
    assert syntax.confidence_valid is False
    assert syntax.format_valid is False
    assert any(
        failure.category is FailureCategory.CONFIDENCE_JUSTIFICATION
        and failure.code.value == "missing_confidence"
        for failure in syntax.failures
    )
    assert result.all_scores_available is True
    assert result.all_format_valid is False
    assert result.all_auxiliary_fields_valid is False
    # Auxiliary-field failures are recorded separately and do not trigger
    # regeneration or make valid six-criterion scores ineligible.
    assert result.retry_eligible is False
    assert result.eligible_for_selection is True
    assert should_retry_attempt(result, attempt=1) is False

    # Missing justification keeps the valid score but marks format failure.
    criteria = _valid_criteria(essay)
    del criteria["Vocabulary"]["justification"]
    result = score_response(
        response_text=json.dumps({"criteria": criteria}),
        **base,
    )
    vocabulary = result.criteria["Vocabulary"]
    assert vocabulary.score_available is True
    assert vocabulary.justification is None
    assert vocabulary.format_valid is False
    assert any(
        failure.code.value == "missing_justification"
        for failure in vocabulary.failures
    )

    # Invalid confidence range/type and blank justification are rejected.
    for bad in (-0.01, 1.01, "0.5", True):
        result = score_response(
            response_text=_response(
                essay, overrides={"Cohesion": {"confidence": bad}}
            ),
            **base,
        )
        cohesion = result.criteria["Cohesion"]
        assert cohesion.score_available is True
        assert cohesion.confidence_valid is False
        assert any(
            failure.code.value == "invalid_confidence"
            for failure in cohesion.failures
        )
    result = score_response(
        response_text=_response(
            essay, overrides={"Cohesion": {"justification": "   "}}
        ),
        **base,
    )
    assert result.criteria["Cohesion"].score_available is True
    assert result.criteria["Cohesion"].justification_valid is False
    assert any(
        failure.code.value == "invalid_justification"
        for failure in result.criteria["Cohesion"].failures
    )


def test_quote_evidence_failures_retain_scores_and_never_trigger_retry(
    scoring_context: dict[str, Any],
) -> None:
    configuration = scoring_context["configuration"]
    essay = scoring_context["essay"]
    base = {
        "essay_text": essay,
        "condition": "full",
        "rubric_payload": scoring_context["payloads"]["full"],
        "configuration": configuration,
    }

    # Missing quotes: score retained, evidence failure, no retry.
    missing_quotes_criteria = _valid_criteria(essay)
    del missing_quotes_criteria["Cohesion"]["quotes"]
    result = score_response(
        response_text=json.dumps({"criteria": missing_quotes_criteria}),
        **base,
    )
    cohesion = result.criteria["Cohesion"]
    assert cohesion.score_available is True
    assert cohesion.score == 1.0
    assert cohesion.quotes_valid is False
    assert cohesion.evidence_valid is False
    assert cohesion.format_valid is False
    assert any(
        failure.code.value == "missing_quotes"
        and failure.category is FailureCategory.QUOTE
        for failure in cohesion.failures
    )
    assert result.all_scores_available is True
    assert result.all_format_valid is False
    assert result.all_evidence_valid is False
    assert result.retry_eligible is False
    assert result.eligible_for_selection is True
    assert result.evidence_failure_count == 1
    assert result.score_failure_count == 0
    assert should_retry_attempt(result, attempt=1) is False

    # Hallucinated quote: score retained, exact false, normalized false.
    result = score_response(
        response_text=_response(
            essay, overrides={"Syntax": {"quotes": ["invented quote absent"]}}
        ),
        **base,
    )
    syntax = result.criteria["Syntax"]
    assert syntax.score_available is True
    assert syntax.score == 1.5
    assert syntax.evidence_valid is False
    assert syntax.quote_checks[0].exact_match is False
    assert syntax.quote_checks[0].normalized_match is False
    assert result.all_scores_available is True
    assert result.retry_eligible is False
    assert result.eligible_for_selection is True

    # Case/whitespace-transformed quote is a normalized diagnostic match only.
    result = score_response(
        response_text=_response(
            essay,
            overrides={
                "Vocabulary": {
                    "quotes": ["  PRACTICE   IMPROVES WRITING  "]
                }
            },
        ),
        **base,
    )
    vocabulary = result.criteria["Vocabulary"]
    assert vocabulary.score_available is True
    assert vocabulary.evidence_valid is False
    check = vocabulary.quote_checks[0]
    assert check.exact_match is False
    assert check.normalized_match is True
    assert any(
        failure.code.value == "quote_not_exact"
        for failure in vocabulary.failures
    )
    assert result.retry_eligible is False
    assert result.eligible_for_selection is True

    # Empty, too many or non-string quotes are structural quote failures.
    for bad_quotes in ([], [""], ["a", "b", "c"], "practice improves writing"):
        result = score_response(
            response_text=_response(
                essay, overrides={"Grammar": {"quotes": bad_quotes}}
            ),
            **base,
        )
        grammar = result.criteria["Grammar"]
        assert grammar.score_available is True
        assert grammar.evidence_valid is False
        assert any(
            failure.code.value in {"invalid_quotes", "missing_quotes"}
            for failure in grammar.failures
        )
        assert result.retry_eligible is False


def test_unicode_newline_and_exact_quote_preservation(
    scoring_context: dict[str, Any],
) -> None:
    configuration = scoring_context["configuration"]
    exact_quote = 'Line two says "practice improves writing" clearly.'
    essay = (
        'Line one with café and em—dash.\n'
        f"{exact_quote}\n"
        "Arabic: العربية; Chinese: 中文; emoji: 😀"
    )
    response = json.dumps(
        {
            "criteria": _valid_criteria(
                essay, overrides={"Cohesion": {"quotes": [exact_quote]}}
            )
        },
        ensure_ascii=False,
    )
    result = score_response(
        response_text=response,
        essay_text=essay,
        condition="names",
        rubric_payload=scoring_context["payloads"]["names"],
        configuration=configuration,
    )
    assert result.all_criteria_fully_valid
    assert result.criteria["Cohesion"].quote_checks[0].exact_match is True
    assert result.criteria["Cohesion"].quotes == (exact_quote,)

    # Embedded newlines remain exact when present and fail exactly when altered.
    multiline_quote = "Line one with café and em—dash.\nLine two says"
    response = json.dumps(
        {
            "criteria": _valid_criteria(
                essay,
                overrides={"Syntax": {"quotes": [multiline_quote]}},
            )
        },
        ensure_ascii=False,
    )
    result = score_response(
        response_text=response,
        essay_text=essay,
        condition="names",
        rubric_payload=scoring_context["payloads"]["names"],
        configuration=configuration,
    )
    assert result.criteria["Syntax"].evidence_valid is True
    assert result.all_evidence_valid is True

    altered_quote = "Line one with café and em—dash. Line two says"
    response = json.dumps(
        {
            "criteria": _valid_criteria(
                essay,
                overrides={"Syntax": {"quotes": [altered_quote]}},
            )
        },
        ensure_ascii=False,
    )
    result = score_response(
        response_text=response,
        essay_text=essay,
        condition="names",
        rubric_payload=scoring_context["payloads"]["names"],
        configuration=configuration,
    )
    check = result.criteria["Syntax"].quote_checks[0]
    assert check.exact_match is False
    assert check.normalized_match is True
    assert result.criteria["Syntax"].score_available is True


def test_malformed_json_fences_and_structural_schema_fail_closed(
    scoring_context: dict[str, Any],
) -> None:
    configuration = scoring_context["configuration"]
    essay = scoring_context["essay"]
    base = {
        "essay_text": essay,
        "condition": "full",
        "rubric_payload": scoring_context["payloads"]["full"],
        "configuration": configuration,
    }
    valid_json = _response(essay)

    # A single wrapping fence is deterministically removed.
    fenced = f"```json\n{valid_json}\n```"
    result = score_response(response_text=fenced, **base)
    assert result.extraction_method == "fenced_json"
    assert result.all_criteria_fully_valid

    for malformed in (
        "",
        "   ",
        f"Here is the score: {valid_json}",
        valid_json + "\n" + valid_json,
        "{not valid json}",
        "```json\n{not valid json}\n```",
        "```json\n" + valid_json,
    ):
        result = score_response(response_text=malformed, **base)
        assert result.parsed is False
        assert result.all_scores_available is False
        assert result.retry_eligible is True
        assert result.eligible_for_selection is False
        assert result.score_failure_count >= 1
        assert any(
            failure.category is FailureCategory.PARSE
            for failure in result.failures
        )

    # Non-object top-level JSON and extra/forbidden top-level keys fail closed.
    result = score_response(response_text=json.dumps([valid_json]), **base)
    assert result.top_level_valid is False
    assert result.all_scores_available is False
    assert any(
        failure.code.value == "top_level_not_object"
        for failure in result.failures
    )

    criteria = _valid_criteria(essay)
    result = score_response(
        response_text=json.dumps(
            {"criteria": criteria, "Overall": 4.0}
        ),
        **base,
    )
    assert result.top_level_valid is False
    assert result.retry_eligible is True
    assert result.eligible_for_selection is False
    assert any(
        failure.code.value == "invalid_top_level_keys"
        and failure.category is FailureCategory.SCHEMA
        for failure in result.failures
    )

    # Extra criterion and duplicate JSON keys are rejected.
    criteria["Overall"] = {
        "score": 4.0,
        "confidence": 0.5,
        "justification": "Holistic is forbidden.",
        "quotes": ["practice improves writing"],
    }
    result = score_response(
        response_text=json.dumps({"criteria": criteria}), **base
    )
    assert result.top_level_valid is False
    assert any(
        failure.code.value == "unexpected_criterion"
        for failure in result.failures
    )
    duplicate_key_json = valid_json.replace(
        '"criteria":', '"criteria": {}, "criteria":', 1
    )
    result = score_response(response_text=duplicate_key_json, **base)
    assert result.parsed is False
    assert any(
        failure.code.value == "duplicate_json_key"
        for failure in result.failures
    )


def test_retry_policy_and_attempt_selection_retain_first_attempt(
    scoring_context: dict[str, Any],
) -> None:
    configuration = scoring_context["configuration"]
    essay = scoring_context["essay"]
    base = {
        "essay_text": essay,
        "condition": "full",
        "rubric_payload": scoring_context["payloads"]["full"],
        "configuration": configuration,
    }
    first_failed = score_response(
        response_text="{broken json", attempt=1, **base
    )
    second_valid = score_response(
        response_text=_response(essay), attempt=2, **base
    )
    assert should_retry_attempt(first_failed, attempt=1) is True
    assert should_retry_attempt(second_valid, attempt=2) is False
    selection = select_first_eligible_attempt([first_failed, second_valid])
    assert selection.selected is second_valid
    assert selection.selected_attempt_number == 2
    assert selection.first_attempt_valid is False
    assert selection.recovered is True
    assert selection.exhausted is False
    assert len(selection.attempts) == 2
    assert selection.attempts[0] is first_failed
    assert selection.to_dict()["first_attempt_valid"] is False
    assert selection.to_dict()["recovered"] is True

    # First attempt valid (even with evidence-only failure) is selected.
    evidence_failed = score_response(
        response_text=_response(essay, overrides={"Cohesion": {"quotes": ["nonexistent"]}}),
        attempt=1,
        **base,
    )
    assert should_retry_attempt(evidence_failed, attempt=1) is False
    selection = select_first_eligible_attempt([evidence_failed])
    assert selection.selected is evidence_failed
    assert selection.first_attempt_valid is True
    assert selection.recovered is False

    # Two failed attempts exhaust the policy; no scores are fabricated.
    second_failed = score_response(
        response_text=_response(
            essay, overrides={"Cohesion": {"score": 3.25}}
        ),
        attempt=2,
        **base,
    )
    selection = select_first_eligible_attempt([first_failed, second_failed])
    assert selection.selected is None
    assert selection.first_attempt_valid is False
    assert selection.recovered is False
    assert selection.exhausted is True
    with pytest.raises(ValueError, match="At most 2 attempts"):
        select_first_eligible_attempt(
            [first_failed, second_failed, second_valid]
        )
    with pytest.raises(ValueError, match="Attempt numbers"):
        select_first_eligible_attempt([first_failed, first_failed])


def test_evaluate_response_can_be_called_without_configuration_for_unit_parsing(
    scoring_context: dict[str, Any],
) -> None:
    result = evaluate_response(
        _response(scoring_context["essay"]),
        scoring_context["essay"],
        condition="full",
        rubric_payload_sha256="a" * 64,
    )
    assert result.all_criteria_fully_valid
    assert result.rubric_payload_sha256 == "a" * 64
    assert result.expected_payload_sha256 == "a" * 64
    assert result.configuration_sha256 == ""
