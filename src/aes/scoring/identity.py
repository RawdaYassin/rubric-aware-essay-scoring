"""Stable scoring-request identities.

A request identity is a canonical JSON SHA-256 over:

- dataset version;
- essay identifier (bookkeeping only; never rendered into a prompt);
- exact essay-text SHA-256;
- model identifier and immutable revision;
- experimental condition;
- repeat number;
- scoring-configuration SHA-256;
- effective generation-configuration SHA-256;
- exact rendered prompt SHA-256.

Changing any input produces a distinct identity. The identifier is safe to use
as a single path component in the private result store.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping, Sequence

from aes.backends.base import BackendMessage, GenerationConfig, ModelIdentity
from aes.canonical_json import canonical_json_sha256
from aes.data.schema import essay_text_sha256
from aes.rubrics.conditions import CONDITIONS
from aes.scoring.config import (
    ScoringConfiguration,
    validate_scoring_configuration,
)

REQUEST_IDENTITY_SCHEMA_VERSION = "aes.scoring_request_identity.v1"
_HEX_SHA256 = re.compile(r"[0-9a-f]{64}")


def prompt_messages_sha256(
    messages: Sequence[BackendMessage | Mapping[str, str]],
) -> str:
    """Hash the exact structured system/user messages that will be sent."""
    normalized: list[dict[str, str]] = []
    for message in messages:
        if isinstance(message, BackendMessage):
            normalized.append(message.to_dict())
        elif isinstance(message, Mapping):
            role = message.get("role")
            content = message.get("content")
            if not isinstance(role, str) or not isinstance(content, str):
                raise TypeError("prompt messages require string role and content")
            normalized.append({"role": role, "content": content})
        else:
            raise TypeError("prompt messages must be BackendMessage or mappings")
    if len(normalized) != 2:
        raise ValueError("a scoring prompt must contain exactly system and user messages")
    if [message["role"] for message in normalized] != ["system", "user"]:
        raise ValueError("prompt messages must be system then user")
    return canonical_json_sha256({"messages": normalized})


@dataclass(frozen=True)
class ScoringRequestIdentity:
    """Immutable identity for one dataset/essay/model/condition/repeat call."""

    dataset_version: str
    essay_id: str
    essay_text_sha256: str
    model_id: str
    model_revision: str
    condition: str
    repeat: int
    scoring_configuration_sha256: str
    generation_config_sha256: str
    prompt_sha256: str
    request_id: str
    schema_version: str = REQUEST_IDENTITY_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != REQUEST_IDENTITY_SCHEMA_VERSION:
            raise ValueError(
                f"Unexpected request identity schema_version: {self.schema_version!r}"
            )
        for label, value in (
            ("dataset_version", self.dataset_version),
            ("essay_id", self.essay_id),
            ("model_id", self.model_id),
            ("model_revision", self.model_revision),
        ):
            if not isinstance(value, str) or value.strip() == "":
                raise ValueError(f"{label} must be a nonempty string")
        if self.condition not in CONDITIONS:
            raise ValueError(
                f"condition must be one of {list(CONDITIONS)}, got {self.condition!r}"
            )
        if isinstance(self.repeat, bool) or not isinstance(self.repeat, int):
            raise TypeError("repeat must be an integer")
        if self.repeat < 1:
            raise ValueError("repeat must be a positive integer")
        for label, value in (
            ("essay_text_sha256", self.essay_text_sha256),
            ("scoring_configuration_sha256", self.scoring_configuration_sha256),
            ("generation_config_sha256", self.generation_config_sha256),
            ("prompt_sha256", self.prompt_sha256),
            ("request_id", self.request_id),
        ):
            if not isinstance(value, str) or not _HEX_SHA256.fullmatch(value):
                raise ValueError(f"{label} must be a lowercase 64-character SHA-256")

    def identity_payload(self) -> dict[str, Any]:
        return {
            "schema_version": REQUEST_IDENTITY_SCHEMA_VERSION,
            "dataset_version": self.dataset_version,
            "essay_id": self.essay_id,
            "essay_text_sha256": self.essay_text_sha256,
            "model_id": self.model_id,
            "model_revision": self.model_revision,
            "condition": self.condition,
            "repeat": self.repeat,
            "scoring_configuration_sha256": self.scoring_configuration_sha256,
            "generation_config_sha256": self.generation_config_sha256,
            "prompt_sha256": self.prompt_sha256,
        }

    def expected_request_id(self) -> str:
        return canonical_json_sha256(self.identity_payload())

    def verify(self) -> None:
        if self.request_id != self.expected_request_id():
            raise ValueError(
                "Scoring request identity hash mismatch: expected "
                f"{self.expected_request_id()}, got {self.request_id}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.identity_payload(),
            "request_id": self.request_id,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ScoringRequestIdentity":
        identity = cls(
            dataset_version=str(payload["dataset_version"]),
            essay_id=str(payload["essay_id"]),
            essay_text_sha256=str(payload["essay_text_sha256"]),
            model_id=str(payload["model_id"]),
            model_revision=str(payload["model_revision"]),
            condition=str(payload["condition"]),
            repeat=int(payload["repeat"]),
            scoring_configuration_sha256=str(
                payload["scoring_configuration_sha256"]
            ),
            generation_config_sha256=str(payload["generation_config_sha256"]),
            prompt_sha256=str(payload["prompt_sha256"]),
            request_id=str(payload["request_id"]),
            schema_version=str(
                payload.get("schema_version", REQUEST_IDENTITY_SCHEMA_VERSION)
            ),
        )
        identity.verify()
        return identity


def build_scoring_request_identity(
    *,
    dataset_version: str,
    essay_id: str,
    essay_text: str,
    model: ModelIdentity,
    condition: str,
    repeat: int,
    configuration: ScoringConfiguration,
    generation: GenerationConfig,
    prompt_messages: Sequence[BackendMessage | Mapping[str, str]],
) -> ScoringRequestIdentity:
    """Construct and verify a deterministic request identity."""
    if not isinstance(model, ModelIdentity):
        raise TypeError("model must be a ModelIdentity")
    if not isinstance(generation, GenerationConfig):
        raise TypeError("generation must be a GenerationConfig")
    if not isinstance(configuration, ScoringConfiguration):
        raise TypeError("configuration must be a ScoringConfiguration")
    validate_scoring_configuration(configuration)
    if not isinstance(essay_text, str):
        raise TypeError("essay_text must be a string")
    prompt_hash = prompt_messages_sha256(prompt_messages)
    payload = {
        "schema_version": REQUEST_IDENTITY_SCHEMA_VERSION,
        "dataset_version": dataset_version,
        "essay_id": essay_id,
        "essay_text_sha256": essay_text_sha256(essay_text),
        "model_id": model.model_id,
        "model_revision": model.revision,
        "condition": condition,
        "repeat": repeat,
        "scoring_configuration_sha256": configuration.configuration_sha256,
        "generation_config_sha256": generation.configuration_sha256(),
        "prompt_sha256": prompt_hash,
    }
    identity = ScoringRequestIdentity(
        dataset_version=dataset_version,
        essay_id=essay_id,
        essay_text_sha256=payload["essay_text_sha256"],
        model_id=model.model_id,
        model_revision=model.revision,
        condition=condition,
        repeat=repeat,
        scoring_configuration_sha256=configuration.configuration_sha256,
        generation_config_sha256=payload["generation_config_sha256"],
        prompt_sha256=prompt_hash,
        request_id=canonical_json_sha256(payload),
    )
    identity.verify()
    return identity


def request_identity_is_distinct(
    first: ScoringRequestIdentity, second: ScoringRequestIdentity
) -> bool:
    """Return True when two identities differ in request id or any input."""
    return first.request_id != second.request_id or (
        first.identity_payload() != second.identity_payload()
    )


def identity_mapping(identity: ScoringRequestIdentity) -> Mapping[str, Any]:
    """Read-only identity view for private metadata composition."""
    return MappingProxyType(identity.to_dict())
