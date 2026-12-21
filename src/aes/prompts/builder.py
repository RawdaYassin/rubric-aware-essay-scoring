"""Backend-independent deterministic prompt builder for scorer conditions.

The builder accepts only essay text, writing prompt, experimental condition and
a validated condition rubric payload. It never accepts or emits essay IDs,
gold labels, demographics, lexical features, split indicators, rater fields or
hidden condition/shuffle metadata. Untrusted essay and writing-prompt strings
are serialized as JSON string literals and verified by exact JSON round-trip.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Mapping

from aes.canonical_json import (
    canonical_json_bytes,
    canonical_json_text,
    json_string_literal,
)
from aes.prompts.templates import (
    RESPONSE_SPECIFICATION_SHA256,
    SYSTEM_INSTRUCTION,
    SYSTEM_INSTRUCTION_SHA256,
    USER_MESSAGE_TEMPLATE,
    USER_MESSAGE_TEMPLATE_SHA256,
)
from aes.rubrics.conditions import (
    CONDITIONS,
    validate_condition_payload,
    verify_registered_condition_payload,
)


@dataclass(frozen=True)
class PromptMessage:
    """One structured chat message (role + exact content)."""

    role: str
    content: str

    def to_dict(self) -> dict[str, str]:
        return {"role": self.role, "content": self.content}


@dataclass(frozen=True)
class BuiltPrompt:
    """Deterministic system/user messages plus serialization provenance."""

    condition: str
    system_message: PromptMessage
    user_message: PromptMessage
    rubric_payload_json: str
    serialized_writing_prompt: str
    serialized_essay: str
    rubric_payload_sha256: str
    system_instruction_sha256: str
    user_message_template_sha256: str
    response_specification_sha256: str

    @property
    def messages(self) -> list[dict[str, str]]:
        """Return OpenAI-style structured messages for a backend adapter."""
        return [self.system_message.to_dict(), self.user_message.to_dict()]


def _require_text(value: Any, label: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{label} must be a string")
    if value.strip() == "":
        raise ValueError(f"{label} must be non-empty")
    return value


def serialize_untrusted_text(text: str) -> str:
    """Serialize untrusted text as a JSON string literal and verify round-trip."""
    if not isinstance(text, str):
        raise TypeError("untrusted text must be a string")
    serialized = json_string_literal(text)
    if json.loads(serialized) != text:
        raise ValueError("untrusted text failed exact JSON round-trip verification")
    return serialized


def build_prompt(
    *,
    essay_text: str,
    writing_prompt: str,
    condition: str,
    rubric_payload: Mapping[str, Any],
) -> BuiltPrompt:
    """Build deterministic system and user messages for one essay/condition.

    The system instruction and user-message template are identical for every
    condition; only the canonical serialized rubric payload changes. Original
    essay and writing-prompt text is preserved exactly and never truncated.
    """
    if condition not in CONDITIONS:
        raise ValueError(
            f"Unknown experimental condition {condition!r}; expected one of {CONDITIONS}"
        )
    validate_condition_payload(rubric_payload, condition)
    verified_payload_sha256 = verify_registered_condition_payload(
        rubric_payload, condition
    )
    essay = _require_text(essay_text, "essay_text")
    prompt = _require_text(writing_prompt, "writing_prompt")

    rubric_payload_json = canonical_json_text(dict(rubric_payload))
    if json.loads(rubric_payload_json) != dict(rubric_payload):
        raise ValueError("Rubric payload failed canonical JSON round-trip verification")
    serialized_essay = serialize_untrusted_text(essay)
    serialized_writing_prompt = serialize_untrusted_text(prompt)

    user_content = USER_MESSAGE_TEMPLATE.format(
        condition_rubric_json=rubric_payload_json,
        serialized_writing_prompt=serialized_writing_prompt,
        serialized_essay=serialized_essay,
    )
    if serialized_essay not in user_content or serialized_writing_prompt not in user_content:
        raise ValueError("Rendered user message did not contain serialized untrusted data")

    return BuiltPrompt(
        condition=condition,
        system_message=PromptMessage(role="system", content=SYSTEM_INSTRUCTION),
        user_message=PromptMessage(role="user", content=user_content),
        rubric_payload_json=rubric_payload_json,
        serialized_writing_prompt=serialized_writing_prompt,
        serialized_essay=serialized_essay,
        rubric_payload_sha256=verified_payload_sha256,
        system_instruction_sha256=SYSTEM_INSTRUCTION_SHA256,
        user_message_template_sha256=USER_MESSAGE_TEMPLATE_SHA256,
        response_specification_sha256=RESPONSE_SPECIFICATION_SHA256,
    )


def verify_prompt_condition_parity(
    built_prompts: Mapping[str, BuiltPrompt],
) -> None:
    """Mechanically verify rendered conditions differ only in rubric payload.

    Requires exactly the three experimental conditions. Checks that the system
    instruction, template/contract hashes, and rendered user-message text
    outside the canonical rubric payload are identical across conditions; any
    difference in essay or writing-prompt serialization therefore fails.
    """
    if set(built_prompts) != set(CONDITIONS):
        raise ValueError(
            f"Expected rendered prompts for {list(CONDITIONS)}, "
            f"found {sorted(built_prompts)}"
        )
    template_parts = USER_MESSAGE_TEMPLATE.split("{condition_rubric_json}")
    if len(template_parts) != 2:
        raise ValueError("User message template must contain one rubric payload slot")
    prefix, suffix_template = template_parts
    normalized_messages: list[str] = []
    for condition in CONDITIONS:
        built = built_prompts[condition]
        if built.condition != condition:
            raise ValueError(
                f"Built prompt condition mismatch: key {condition!r}, "
                f"object {built.condition!r}"
            )
        if (
            built.system_message.role != "system"
            or built.system_message.content != SYSTEM_INSTRUCTION
        ):
            raise ValueError(f"System instruction drift for condition {condition!r}")
        if built.user_message.role != "user":
            raise ValueError(f"User message role invalid for condition {condition!r}")
        content = built.user_message.content
        if not content.startswith(prefix):
            raise ValueError(
                f"Rendered user message template prefix changed for {condition!r}"
            )
        after_prefix = content[len(prefix) :]
        if not after_prefix.startswith(built.rubric_payload_json):
            raise ValueError(
                f"Rendered user message payload segment mismatch for {condition!r}"
            )
        remainder = after_prefix[len(built.rubric_payload_json) :]
        expected_remainder = suffix_template.format(
            serialized_writing_prompt=built.serialized_writing_prompt,
            serialized_essay=built.serialized_essay,
        )
        if remainder != expected_remainder:
            raise ValueError(
                f"Rendered user message template suffix changed for {condition!r}"
            )
        normalized_messages.append(prefix + "{condition_rubric_json}" + remainder)
    if len(set(normalized_messages)) != 1:
        raise ValueError("Rendered prompts differ outside the rubric payload")
    expected_hashes = {
        "system": SYSTEM_INSTRUCTION_SHA256,
        "user_template": USER_MESSAGE_TEMPLATE_SHA256,
        "response_spec": RESPONSE_SPECIFICATION_SHA256,
    }
    for condition in CONDITIONS:
        built = built_prompts[condition]
        if (
            built.system_instruction_sha256 != expected_hashes["system"]
            or built.user_message_template_sha256 != expected_hashes["user_template"]
            or built.response_specification_sha256 != expected_hashes["response_spec"]
        ):
            raise ValueError(f"Frozen prompt contract hash drift for {condition!r}")


def render_prompt_messages(
    *,
    essay_text: str,
    writing_prompt: str,
    condition: str,
    rubric_payload: Mapping[str, Any],
) -> list[dict[str, str]]:
    """Convenience wrapper returning only structured system/user dicts."""
    return build_prompt(
        essay_text=essay_text,
        writing_prompt=writing_prompt,
        condition=condition,
        rubric_payload=rubric_payload,
    ).messages
