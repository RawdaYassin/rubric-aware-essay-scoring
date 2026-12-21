"""Deterministic synthetic essays, placeholder rubric and response fixture.

Everything in this module is synthetic. The placeholder rubric descriptors are
not the official ELLIPSE rubric and must never be interpreted as scores or
research outcomes. Synthetic workloads exist only to measure runtime/memory
feasibility and exercise validation/persistence; no QWK, MAE, accuracy or other
quality metric is computed from them.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping, Sequence

from aes.backends.base import GenerationConfig, ModelIdentity
from aes.canonical_json import canonical_json_sha256, sha256_text
from aes.data.schema import CRITERIA, SCORE_GRID
from aes.prompts.builder import build_prompt
from aes.rubrics.canonical import NORMALIZATION, SCORE_LEVEL_KEYS
from aes.rubrics.conditions import (
    CONDITIONS,
    condition_payload_sha256,
    generate_condition_payloads,
    load_protocol_shuffle_mapping,
)
from aes.scoring import (
    ScoringConfiguration,
    ScoringRequest,
    build_scoring_configuration,
)

SYNTHETIC_DATASET_VERSION = "aes-synthetic-benchmark-v1"
SYNTHETIC_WORKLOAD_TOKEN_TARGETS: tuple[int, ...] = (256, 512, 1024, 2048)
SYNTHETIC_WRITING_PROMPT = (
    "Synthetic benchmark prompt (not a student prompt): explain how deliberate "
    "practice and feedback can improve writing."
)
SYNTHETIC_RUBRIC_FILENAME = "SYNTHETIC_PLACEHOLDER_RUBRIC_NOT_OFFICIAL.txt"
SYNTHETIC_RUBRIC_SOURCE_SHA256 = sha256_text(
    "synthetic placeholder rubric source; not the official ELLIPSE rubric"
)


def _estimated_words(target_tokens: int) -> int:
    # English prose is roughly 1.33 tokens per word. This is only a target
    # length generator; actual tokenizer input-token counts are measured during
    # cloud execution and recorded with every response.
    return max(24, round(target_tokens * 0.75))


def synthetic_essay(target_tokens: int) -> str:
    """Return one deterministic synthetic essay with approximate token scale."""
    if target_tokens not in SYNTHETIC_WORKLOAD_TOKEN_TARGETS:
        raise ValueError(
            "target_tokens must be one of "
            f"{list(SYNTHETIC_WORKLOAD_TOKEN_TARGETS)}, got {target_tokens!r}"
        )
    opening = (
        f"Synthetic benchmark essay {target_tokens} begins with a verifiable "
        "observation"
    )
    filler_templates = (
        "The learner describes a concrete revision choice and explains why it changed the draft.",
        "A second sentence connects the practice routine with clearer organization and word choice.",
        "The paragraph records feedback from a teacher and a peer without claiming real student authorship.",
        "Another synthetic detail notes that grammar and conventions were checked after drafting.",
        "The example closes by linking deliberate practice with measurable revision habits.",
        "This sentence exists only to extend the deterministic benchmark fixture.",
    )
    sentences = [opening + "."]
    target_words = _estimated_words(target_tokens)
    word_count = len(opening.split()) + 1
    index = 0
    while word_count < target_words:
        sentence = filler_templates[index % len(filler_templates)]
        if index >= len(filler_templates):
            sentence = f"{sentence[:-1]} (repetition {index // len(filler_templates)})."
        sentences.append(sentence)
        word_count += len(sentence.split())
        index += 1
    return " ".join(sentences)


@dataclass(frozen=True)
class SyntheticWorkload:
    """One synthetic essay fixture used identically in all three conditions."""

    target_tokens: int
    essay_id: str
    essay_text: str
    writing_prompt: str = SYNTHETIC_WRITING_PROMPT

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "target_tokens": self.target_tokens,
            "essay_words": len(self.essay_text.split()),
            "essay_chars": len(self.essay_text),
            "same_essay_across_conditions": True,
            "synthetic_only": True,
        }


@dataclass(frozen=True)
class SyntheticBenchmarkContext:
    """Placeholder rubric/configuration and deterministic synthetic essays."""

    rubric: Mapping[str, Any]
    mapping: Mapping[str, str]
    payloads: Mapping[str, Mapping[str, Any]]
    configuration: ScoringConfiguration
    workloads: Mapping[int, SyntheticWorkload]

    def workload(self, target_tokens: int) -> SyntheticWorkload:
        try:
            return self.workloads[target_tokens]
        except KeyError as exc:
            raise KeyError(
                f"Unknown synthetic workload target {target_tokens!r}"
            ) from exc

    def request(
        self,
        *,
        target_tokens: int,
        condition: str,
        repeat: int,
        model: ModelIdentity,
        generation: GenerationConfig,
        essay_id_suffix: str = "",
    ) -> ScoringRequest:
        workload = self.workload(target_tokens)
        return ScoringRequest(
            dataset_version=SYNTHETIC_DATASET_VERSION,
            essay_id=f"{workload.essay_id}{essay_id_suffix}",
            essay_text=workload.essay_text,
            writing_prompt=workload.writing_prompt,
            condition=condition,
            repeat=repeat,
            rubric_payload=self.payloads[condition],
            configuration=self.configuration,
            model=model,
            generation=generation,
        )

    def public_provenance(self) -> dict[str, Any]:
        return {
            "dataset_version": SYNTHETIC_DATASET_VERSION,
            "dataset_kind": "synthetic_placeholder",
            "workloads": [
                {
                    "target_tokens": target,
                    "essay_words": len(self.workloads[target].essay_text.split()),
                }
                for target in sorted(self.workloads)
            ],
            "rubric_sha256": self.configuration.canonical_rubric_sha256,
            "condition_payload_sha256": dict(
                self.configuration.condition_payload_sha256
            ),
            "scoring_configuration_sha256": (
                self.configuration.configuration_sha256
            ),
            "official_rubric_used": False,
            "student_essays_used": False,
            "held_out_data_used": False,
            "quality_metrics_computed": False,
        }


def build_synthetic_canonical_rubric() -> dict[str, Any]:
    """Return a structurally valid placeholder rubric (not official content)."""
    descriptors: dict[str, dict[str, str]] = {}
    for criterion in CRITERIA:
        descriptors[criterion] = {
            level: (
                f"Synthetic placeholder descriptor for {criterion} at level "
                f"{level}; benchmark fixture only and not official rubric text."
            )
            for level in SCORE_LEVEL_KEYS
        }
    return {
        "schema_version": "aes.canonical_rubric.v1",
        "source": {
            "filename": SYNTHETIC_RUBRIC_FILENAME,
            "sha256": SYNTHETIC_RUBRIC_SOURCE_SHA256,
        },
        "criteria_order": list(CRITERIA),
        "score_levels": list(SCORE_LEVEL_KEYS),
        "allowed_scores": list(SCORE_GRID),
        "descriptors": descriptors,
        "normalization": dict(NORMALIZATION),
    }


def build_synthetic_context(
    *,
    workload_tokens: Sequence[int] = SYNTHETIC_WORKLOAD_TOKEN_TARGETS,
) -> SyntheticBenchmarkContext:
    """Build the placeholder rubric, verified bindings and synthetic workloads."""
    targets = tuple(int(target) for target in workload_tokens)
    if not targets or len(set(targets)) != len(targets):
        raise ValueError("workload_tokens must be a nonempty sequence of unique targets")
    for target in targets:
        if target not in SYNTHETIC_WORKLOAD_TOKEN_TARGETS:
            raise ValueError(
                f"Unsupported synthetic workload target {target}; expected subset of "
                f"{SYNTHETIC_WORKLOAD_TOKEN_TARGETS}"
            )
    rubric = build_synthetic_canonical_rubric()
    mapping = load_protocol_shuffle_mapping()
    payloads = generate_condition_payloads(rubric, mapping=mapping)
    canonical_sha = canonical_json_sha256(rubric)
    expected_payload_hashes = {
        condition: condition_payload_sha256(payloads[condition])
        for condition in CONDITIONS
    }
    # Separate from official hashes: explicit expected hashes verify the
    # synthetic rubric and payloads without ever comparing them to the
    # official canonical rubric binding.
    configuration = build_scoring_configuration(
        rubric,
        payloads,
        mapping=mapping,
        expected_canonical_rubric_sha256=canonical_sha,
        expected_condition_payload_sha256=expected_payload_hashes,
    )
    workloads = {
        target: SyntheticWorkload(
            target_tokens=target,
            essay_id=f"SYNTHETIC-WORKLOAD-{target:04d}",
            essay_text=synthetic_essay(target),
        )
        for target in targets
    }
    return SyntheticBenchmarkContext(
        rubric=MappingProxyType(rubric),
        mapping=MappingProxyType(dict(mapping)),
        payloads=MappingProxyType(
            {condition: MappingProxyType(dict(payload)) for condition, payload in payloads.items()}
        ),
        configuration=configuration,
        workloads=MappingProxyType(workloads),
    )


def synthetic_response(
    essay_text: str,
    *,
    condition: str = "full",
    score_offset: int = 0,
) -> str:
    """Return a schema-valid synthetic model response (not real inference).

    The quote is an exact substring of the synthetic essay so the deterministic
    T03 parser/validator can measure full compliance and exact-quote
    availability during mocked benchmark tests.
    """
    first_sentence = essay_text.split(".", 1)[0] + "."
    if first_sentence not in essay_text:
        raise ValueError("synthetic essay has no verifiable opening sentence")
    criteria: dict[str, dict[str, Any]] = {}
    for index, criterion in enumerate(CRITERIA):
        grid_index = (index + score_offset) % len(SCORE_GRID)
        criteria[criterion] = {
            "score": SCORE_GRID[grid_index],
            "confidence": round(0.5 + 0.05 * index, 2),
            "justification": (
                f"Synthetic benchmark justification for {criterion} under the "
                f"{condition} condition; generated only for interface testing and "
                "not a research rating."
            ),
            "quotes": [first_sentence],
        }
    return json.dumps({"criteria": criteria}, ensure_ascii=False)


def verify_synthetic_prompt_integrity(
    context: SyntheticBenchmarkContext,
    *,
    target_tokens: int,
) -> dict[str, Any]:
    """Verify the placeholder rubric renders across all conditions identically."""
    workload = context.workload(target_tokens)
    built = {}
    for condition in CONDITIONS:
        prompt = build_prompt(
            essay_text=workload.essay_text,
            writing_prompt=workload.writing_prompt,
            condition=condition,
            rubric_payload=context.payloads[condition],
        )
        if prompt.messages[0]["content"] != build_prompt(
            essay_text=workload.essay_text,
            writing_prompt=workload.writing_prompt,
            condition="full",
            rubric_payload=context.payloads["full"],
        ).messages[0]["content"]:
            raise ValueError("Synthetic prompt system instruction differs across conditions")
        built[condition] = prompt
    return {
        "target_tokens": target_tokens,
        "conditions": list(CONDITIONS),
        "system_instruction_sha256": built["full"].system_instruction_sha256,
        "same_essay_across_conditions": True,
        "rubric_payload_sha256": {
            condition: built[condition].rubric_payload_sha256
            for condition in CONDITIONS
        },
    }
