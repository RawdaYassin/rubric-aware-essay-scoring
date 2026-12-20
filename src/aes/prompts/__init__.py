"""Backend-independent prompt templates, contract and deterministic builder."""

from aes.prompts.builder import (
    BuiltPrompt,
    PromptMessage,
    build_prompt,
    render_prompt_messages,
    serialize_untrusted_text,
    verify_prompt_condition_parity,
)
from aes.prompts.templates import (
    RESPONSE_SPECIFICATION,
    RESPONSE_SPECIFICATION_SHA256,
    SYSTEM_INSTRUCTION,
    SYSTEM_INSTRUCTION_SHA256,
    USER_MESSAGE_TEMPLATE,
    USER_MESSAGE_TEMPLATE_SHA256,
    prompt_contract_hashes,
)

__all__ = [
    "BuiltPrompt",
    "PromptMessage",
    "RESPONSE_SPECIFICATION",
    "RESPONSE_SPECIFICATION_SHA256",
    "SYSTEM_INSTRUCTION",
    "SYSTEM_INSTRUCTION_SHA256",
    "USER_MESSAGE_TEMPLATE",
    "USER_MESSAGE_TEMPLATE_SHA256",
    "build_prompt",
    "prompt_contract_hashes",
    "render_prompt_messages",
    "serialize_untrusted_text",
    "verify_prompt_condition_parity",
]
