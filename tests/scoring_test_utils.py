"""Shared synthetic fixtures for T03 hardening, backend and workflow tests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from aes.backends.base import GenerationConfig, ModelIdentity
from aes.canonical_json import canonical_json_sha256
from aes.data.schema import CRITERIA
from aes.rubrics.conditions import (
    generate_condition_payloads,
    load_protocol_shuffle_mapping,
)
from aes.rubrics.extraction import extract_rubric_from_docx
from aes.scoring import (
    ScoringRequest,
    build_scoring_configuration,
)
from rubric_docx import build_synthetic_rubric_docx


def build_scoring_context(tmp_path: Path) -> dict[str, Any]:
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
        "Line one with café and em—dash.\n"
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


def valid_criteria(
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
            "justification": (
                f"Criterion-specific synthetic justification for {criterion}."
            ),
            "quotes": [quote],
        }
    for criterion, changes in (overrides or {}).items():
        if changes is None:
            del criteria[criterion]
        else:
            criteria[criterion].update(changes)
    return criteria


def valid_response(
    essay: str,
    *,
    overrides: dict[str, dict[str, Any]] | None = None,
) -> str:
    return json.dumps(
        {"criteria": valid_criteria(essay, overrides=overrides)},
        ensure_ascii=False,
    )


def make_request(
    context: dict[str, Any],
    *,
    condition: str = "full",
    essay_id: str = "SYNTHETIC-SECRET-ESSAY-ID",
    dataset_version: str = "ellipse-synthetic-v1",
    repeat: int = 1,
    model: ModelIdentity | None = None,
    generation: GenerationConfig | None = None,
    essay_text: str | None = None,
    writing_prompt: str | None = None,
    configuration: Any = None,
    rubric_payload: Any = None,
) -> ScoringRequest:
    return ScoringRequest(
        dataset_version=dataset_version,
        essay_id=essay_id,
        essay_text=context["essay"] if essay_text is None else essay_text,
        writing_prompt=(
            context["prompt"] if writing_prompt is None else writing_prompt
        ),
        condition=condition,
        repeat=repeat,
        rubric_payload=(
            context["payloads"][condition]
            if rubric_payload is None
            else rubric_payload
        ),
        configuration=(
            context["configuration"] if configuration is None else configuration
        ),
        model=model or ModelIdentity("synthetic/model-a", "rev-0001"),
        generation=generation or GenerationConfig(),
    )
