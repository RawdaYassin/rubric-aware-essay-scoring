"""Hardening tests for numeric overflow, privacy-safe failures and eligibility."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from aes.scoring import (
    FailureCategory,
    select_first_eligible_attempt,
    score_response,
    should_retry_attempt,
)
from scoring_test_utils import (
    build_scoring_context,
    valid_criteria,
    valid_response,
)


@pytest.fixture
def context(tmp_path: Path) -> dict[str, Any]:
    return build_scoring_context(tmp_path)


def _score(context: dict[str, Any], response: str):
    return score_response(
        response_text=response,
        essay_text=context["essay"],
        condition="full",
        rubric_payload=context["payloads"]["full"],
        configuration=context["configuration"],
    )


@pytest.mark.parametrize("bad_score", [10**400, 1e400, -1e400, True, "3.0", 0.0, 6.0, 3.25])
def test_malformed_scores_never_crash_and_are_structured_failures(
    context: dict[str, Any], bad_score: Any
) -> None:
    if isinstance(bad_score, float) and bad_score in {float("inf"), float("-inf")}:
        response = valid_response(context["essay"]).replace(
            '"score": 1.0', '"score": 1e400' if bad_score > 0 else '"score": -1e400', 1
        )
    else:
        response = valid_response(
            context["essay"], overrides={"Cohesion": {"score": bad_score}}
        )
    result = _score(context, response)
    cohesion = result.criteria["Cohesion"]
    assert cohesion.score is None
    assert cohesion.score_available is False
    assert any(
        failure.code.value == "invalid_score"
        for failure in cohesion.failures
    )
    assert result.all_scores_available is False
    assert result.retry_eligible is True
    assert result.eligible_for_selection is False
    # Other criteria remain available; never imputed or combined.
    for criterion in ("Syntax", "Vocabulary", "Phraseology", "Grammar", "Conventions"):
        assert result.criteria[criterion].score_available is True


@pytest.mark.parametrize("bad_confidence", [10**400, 1e400, -1e400, True, "0.5", -0.01, 1.01])
def test_malformed_confidence_never_crashes_and_preserves_scores(
    context: dict[str, Any], bad_confidence: Any
) -> None:
    if isinstance(bad_confidence, float) and bad_confidence in {
        float("inf"),
        float("-inf"),
    }:
        response = valid_response(context["essay"]).replace(
            '"confidence": 0.5',
            '"confidence": 1e400' if bad_confidence > 0 else '"confidence": -1e400',
            1,
        )
    else:
        response = valid_response(
            context["essay"],
            overrides={"Cohesion": {"confidence": bad_confidence}},
        )
    result = _score(context, response)
    cohesion = result.criteria["Cohesion"]
    assert cohesion.score_available is True
    assert cohesion.score == 1.0
    assert cohesion.confidence is None
    assert cohesion.confidence_valid is False
    assert any(
        failure.code.value == "invalid_confidence"
        for failure in cohesion.failures
    )
    assert result.all_scores_available is True
    # Invalid confidence is an auxiliary-field failure: no regeneration.
    assert result.retry_eligible is False
    assert result.eligible_for_selection is True
    assert should_retry_attempt(result, attempt=1) is False


@pytest.mark.parametrize("literal", ["NaN", "Infinity", "-Infinity"])
def test_nonfinite_json_constants_fail_closed_as_parse_failures(
    context: dict[str, Any], literal: str
) -> None:
    response = valid_response(context["essay"]).replace(
        '"score": 1.0', f'"score": {literal}', 1
    )
    result = _score(context, response)
    assert result.parsed is False
    assert result.all_scores_available is False
    assert result.retry_eligible is True
    assert any(
        failure.code.value == "malformed_json" for failure in result.failures
    )


def test_huge_json_integer_in_top_level_and_confidence_does_not_crash(
    context: dict[str, Any],
) -> None:
    # Raw JSON integer beyond float range in both score and confidence positions.
    huge = "9" * 400
    response = valid_response(context["essay"])
    response = response.replace('"score": 1.0', f'"score": {huge}', 1)
    response = response.replace('"confidence": 0.5', f'"confidence": {huge}', 1)
    result = _score(context, response)
    cohesion = result.criteria["Cohesion"]
    assert cohesion.score is None
    assert cohesion.confidence is None
    assert cohesion.score_available is False
    assert any(
        failure.code.value == "invalid_score"
        for failure in cohesion.failures
    )
    assert any(
        failure.code.value == "invalid_confidence"
        for failure in cohesion.failures
    )


def test_public_failure_reporting_never_exposes_generated_canaries(
    context: dict[str, Any],
) -> None:
    top_key = "CANARY_TOP_LEVEL_KEY_7f3a"
    top_value = "CANARY_TOP_LEVEL_VALUE_8c2d"
    criterion_key = "CANARY_CRITERION_KEY_91bd"
    criterion_value = "CANARY_CRITERION_VALUE_44e1"
    field_key = "CANARY_FIELD_KEY_25aa"
    field_value = "CANARY_FIELD_VALUE_bb90"
    criteria = valid_criteria(context["essay"])
    criteria["Cohesion"][field_key] = field_value
    criteria[criterion_key] = {
        "score": 3.0,
        "confidence": 0.5,
        "justification": "Canary value in private justification.",
        "quotes": ["practice improves writing"],
    }
    response = json.dumps(
        {"criteria": criteria, top_key: top_value},
        ensure_ascii=False,
    )
    result = _score(context, response)
    assert result.parsed is True
    assert result.top_level_valid is False
    assert result.retry_eligible is True
    assert result.eligible_for_selection is False

    public = result.to_public_dict()
    public_text = json.dumps(public, ensure_ascii=False, sort_keys=True)
    for canary in (
        top_key,
        top_value,
        criterion_key,
        criterion_value,
        field_key,
        field_value,
        "Canary value in private justification",
    ):
        assert canary not in public_text
    # Fixed failure messages and no arbitrary criterion key in public records.
    for failure in public["failures"]:
        assert failure["message"]
        assert failure["criterion"] != criterion_key
    for criterion_record in public["criteria"].values():
        for failure in criterion_record["failures"]:
            assert failure["message"]
            assert "CANARY" not in failure["message"]
            assert "details" not in failure

    private = result.to_private_dict()
    private_text = json.dumps(private, ensure_ascii=False, sort_keys=True)
    assert top_key in private_text
    assert criterion_key in private_text
    assert field_key in private_text

    # Aggregate public summary also contains only counts.
    from aes.scoring import aggregate_public_summary

    aggregate_text = json.dumps(
        aggregate_public_summary([result]), ensure_ascii=False, sort_keys=True
    )
    assert "CANARY" not in aggregate_text


def test_auxiliary_field_failures_alone_do_not_invalidate_scores_or_retry(
    context: dict[str, Any],
) -> None:
    base = {
        "essay_text": context["essay"],
        "condition": "full",
        "rubric_payload": context["payloads"]["full"],
        "configuration": context["configuration"],
    }
    cases = {
        "invalid_confidence": {"Cohesion": {"confidence": 1.5}},
        "missing_confidence": {"Cohesion": {"confidence": None}},
        "invalid_justification": {"Cohesion": {"justification": "   "}},
        "missing_justification": {"Cohesion": {"justification": None}},
        "invalid_quotes": {"Cohesion": {"quotes": []}},
        "missing_quotes": {"Cohesion": {"quotes": None}},
        "inexact_quote": {"Cohesion": {"quotes": ["not in essay"]}},
    }
    for label, override in cases.items():
        criteria = valid_criteria(context["essay"])
        for criterion, changes in override.items():
            for field, value in changes.items():
                if value is None:
                    del criteria[criterion][field]
                else:
                    criteria[criterion][field] = value
        result = score_response(
            response_text=json.dumps({"criteria": criteria}),
            **base,
        )
        assert result.all_scores_available is True, label
        assert result.eligible_for_selection is True, label
        assert result.score_eligible is True, label
        assert result.retry_eligible is False, label
        assert should_retry_attempt(result, attempt=1) is False, label
        assert result.all_auxiliary_fields_valid is False, label
        selection = select_first_eligible_attempt([result])
        assert selection.selected is result, label
        assert selection.recovered is False, label


def test_structural_and_score_failures_remain_regeneration_eligible(
    context: dict[str, Any],
) -> None:
    base = {
        "essay_text": context["essay"],
        "condition": "full",
        "rubric_payload": context["payloads"]["full"],
        "configuration": context["configuration"],
    }
    responses = {
        "malformed": "{broken json",
        "missing_criterion": json.dumps(
            {
                "criteria": {
                    key: value
                    for key, value in valid_criteria(context["essay"]).items()
                    if key != "Grammar"
                }
            }
        ),
        "extra_top_level": json.dumps(
            {"criteria": valid_criteria(context["essay"]), "Overall": 4.0}
        ),
        "extra_criterion_field": json.dumps(
            {
                "criteria": valid_criteria(
                    context["essay"],
                    overrides={"Cohesion": {"extra": "value"}},
                )
            }
        ),
        "invalid_score": valid_response(
            context["essay"], overrides={"Cohesion": {"score": 3.25}}
        ),
    }
    for label, response in responses.items():
        result = score_response(response_text=response, **base)
        assert result.eligible_for_selection is False, label
        assert result.retry_eligible is True, label
        assert should_retry_attempt(result, attempt=1) is True, label
        assert any(
            failure.category is not FailureCategory.QUOTE
            for failure in result.all_failures
        ), label
