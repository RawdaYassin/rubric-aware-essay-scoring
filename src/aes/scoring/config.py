"""Scoring configuration identity with verified rubric and prompt bindings.

Every scoring configuration pins:

- the canonical rubric JSON SHA-256;
- the verified SHA-256 of each experimental condition payload
  (``full``/``names``/``shuffled``);
- the preregistered shuffle-mapping SHA-256;
- the system instruction, user-message template and shared response-contract
  SHA-256 hashes.

Condition payloads are validated against the canonical rubric and the
preregistered mapping, and expected versus actual payload hashes are checked
before any response is scored. The configuration identity hash is the canonical
JSON SHA-256 over all of these bindings.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping

from aes.canonical_json import canonical_json_sha256
from aes.prompts.templates import prompt_contract_hashes
from aes.rubrics.canonical import validate_canonical_rubric
from aes.rubrics.conditions import (
    CONDITIONS,
    OFFICIAL_CANONICAL_RUBRIC_SHA256,
    OFFICIAL_CONDITION_PAYLOAD_SHA256,
    condition_payload_sha256,
    load_protocol_shuffle_mapping,
    register_verified_condition_payloads,
    validate_condition_payload,
    validate_shuffle_mapping,
)
from aes.rubrics.errors import RubricValidationError

SCORING_CONFIGURATION_SCHEMA_VERSION = "aes.scoring_configuration.v1"
_HEX_SHA256 = re.compile(r"[0-9a-f]{64}")


def _require_sha256(value: Any, label: str) -> str:
    if not isinstance(value, str) or not _HEX_SHA256.fullmatch(value):
        raise RubricValidationError(
            f"{label} must be a lowercase 64-character hex SHA-256"
        )
    return value


@dataclass(frozen=True)
class ScoringConfiguration:
    """Immutable scoring identity and verified condition-payload bindings."""

    schema_version: str
    canonical_rubric_sha256: str
    condition_payload_sha256: Mapping[str, str]
    shuffle_mapping_sha256: str
    system_instruction_sha256: str
    user_message_template_sha256: str
    response_specification_sha256: str
    configuration_sha256: str

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "condition_payload_sha256",
            MappingProxyType(dict(self.condition_payload_sha256)),
        )

    def identity_payload(self) -> dict[str, Any]:
        return {
            "schema_version": SCORING_CONFIGURATION_SCHEMA_VERSION,
            "canonical_rubric_sha256": self.canonical_rubric_sha256,
            "condition_payload_sha256": {
                condition: self.condition_payload_sha256[condition]
                for condition in CONDITIONS
            },
            "shuffle_mapping_sha256": self.shuffle_mapping_sha256,
            "prompt_template_and_contract_sha256": {
                "system_instruction_sha256": self.system_instruction_sha256,
                "user_message_template_sha256": (
                    self.user_message_template_sha256
                ),
                "response_specification_sha256": (
                    self.response_specification_sha256
                ),
            },
        }

    def verify_payload(
        self,
        condition: str,
        rubric_payload: Mapping[str, Any],
    ) -> str:
        """Validate condition payload identity and expected/actual hashes."""
        if condition not in CONDITIONS:
            raise RubricValidationError(
                f"Unknown experimental condition {condition!r}; expected one of {CONDITIONS}"
            )
        if condition not in self.condition_payload_sha256:
            raise RubricValidationError(
                f"Scoring configuration has no verified payload hash for {condition!r}"
            )
        validate_condition_payload(rubric_payload, condition)
        expected = self.condition_payload_sha256[condition]
        actual = condition_payload_sha256(rubric_payload)
        if actual != expected:
            raise RubricValidationError(
                f"{condition} condition payload SHA-256 mismatch before scoring: "
                f"expected {expected}, got {actual}"
            )
        return actual

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.identity_payload(),
            "configuration_sha256": self.configuration_sha256,
        }


def compute_configuration_sha256(identity_payload: Mapping[str, Any]) -> str:
    """Return canonical JSON SHA-256 of a scoring identity payload."""
    return canonical_json_sha256(dict(identity_payload))


def validate_scoring_configuration(config: ScoringConfiguration) -> None:
    """Fail closed if a scoring configuration identity is malformed or drifting."""
    if not isinstance(config, ScoringConfiguration):
        raise TypeError("config must be a ScoringConfiguration")
    if config.schema_version != SCORING_CONFIGURATION_SCHEMA_VERSION:
        raise RubricValidationError(
            f"Unexpected scoring configuration schema_version: {config.schema_version!r}"
        )
    if set(config.condition_payload_sha256) != set(CONDITIONS):
        raise RubricValidationError(
            "Scoring configuration must bind exactly the three experimental conditions"
        )
    for label, value in (
        ("canonical_rubric_sha256", config.canonical_rubric_sha256),
        ("shuffle_mapping_sha256", config.shuffle_mapping_sha256),
        ("system_instruction_sha256", config.system_instruction_sha256),
        ("user_message_template_sha256", config.user_message_template_sha256),
        ("response_specification_sha256", config.response_specification_sha256),
        ("configuration_sha256", config.configuration_sha256),
    ):
        _require_sha256(value, label)
    for condition in CONDITIONS:
        _require_sha256(
            config.condition_payload_sha256[condition],
            f"condition_payload_sha256[{condition}]",
        )
    frozen_contract = prompt_contract_hashes()
    if (
        config.system_instruction_sha256
        != frozen_contract["system_instruction_sha256"]
        or config.user_message_template_sha256
        != frozen_contract["user_message_template_sha256"]
        or config.response_specification_sha256
        != frozen_contract["response_specification_sha256"]
    ):
        raise RubricValidationError(
            "Scoring configuration prompt-template or response-contract hash drift"
        )
    expected_identity_hash = compute_configuration_sha256(
        config.identity_payload()
    )
    if config.configuration_sha256 != expected_identity_hash:
        raise RubricValidationError(
            "Scoring configuration identity SHA-256 mismatch: expected "
            f"{expected_identity_hash}, got {config.configuration_sha256}"
        )


def build_scoring_configuration(
    canonical_rubric: dict[str, Any],
    payloads: Mapping[str, Mapping[str, Any]],
    *,
    mapping: Mapping[str, str] | None = None,
    expected_canonical_rubric_sha256: str | None = None,
    expected_condition_payload_sha256: Mapping[str, str] | None = None,
    expected_system_instruction_sha256: str | None = None,
    expected_user_message_template_sha256: str | None = None,
    expected_response_specification_sha256: str | None = None,
) -> ScoringConfiguration:
    """Build and verify the immutable identity used before scoring.

    The official canonical rubric, when supplied, defaults to the published
    official rubric/condition hashes, so modified or substituted official
    payloads fail closed even when no explicit expected hashes are passed.
    Explicit expected hashes may always be provided for additional pinning.
    """
    validate_canonical_rubric(canonical_rubric)
    actual_rubric_sha256 = canonical_json_sha256(canonical_rubric)
    preregistered_mapping = load_protocol_shuffle_mapping()
    validated_mapping = (
        preregistered_mapping
        if mapping is None
        else validate_shuffle_mapping(mapping)
    )
    if validated_mapping != preregistered_mapping:
        raise RubricValidationError(
            "Scoring configuration requires the preregistered shuffle mapping"
        )

    if expected_canonical_rubric_sha256 is not None:
        _require_sha256(
            expected_canonical_rubric_sha256,
            "expected_canonical_rubric_sha256",
        )
        if actual_rubric_sha256 != expected_canonical_rubric_sha256:
            raise RubricValidationError(
                "Canonical rubric SHA-256 mismatch before scoring: expected "
                f"{expected_canonical_rubric_sha256}, got {actual_rubric_sha256}"
            )
    elif actual_rubric_sha256 == OFFICIAL_CANONICAL_RUBRIC_SHA256:
        expected_canonical_rubric_sha256 = OFFICIAL_CANONICAL_RUBRIC_SHA256

    actual_payload_hashes = register_verified_condition_payloads(
        canonical_rubric,
        payloads,
        mapping=validated_mapping,
    )

    if expected_condition_payload_sha256 is not None:
        if set(expected_condition_payload_sha256) != set(CONDITIONS):
            raise RubricValidationError(
                "Expected condition payload hashes must cover exactly "
                f"{list(CONDITIONS)}"
            )
        for condition in CONDITIONS:
            expected_hash = _require_sha256(
                expected_condition_payload_sha256[condition],
                f"expected_condition_payload_sha256[{condition}]",
            )
            actual_hash = actual_payload_hashes[condition]
            if actual_hash != expected_hash:
                raise RubricValidationError(
                    f"{condition} condition payload SHA-256 mismatch before "
                    f"scoring: expected {expected_hash}, got {actual_hash}"
                )
    elif actual_rubric_sha256 == OFFICIAL_CANONICAL_RUBRIC_SHA256:
        for condition in CONDITIONS:
            expected_hash = OFFICIAL_CONDITION_PAYLOAD_SHA256[condition]
            actual_hash = actual_payload_hashes[condition]
            if actual_hash != expected_hash:
                raise RubricValidationError(
                    f"{condition} condition payload SHA-256 mismatch before "
                    f"scoring: expected {expected_hash}, got {actual_hash}"
                )

    frozen_contract = prompt_contract_hashes()
    expected_contract = {
        "system_instruction_sha256": (
            expected_system_instruction_sha256
            if expected_system_instruction_sha256 is not None
            else frozen_contract["system_instruction_sha256"]
        ),
        "user_message_template_sha256": (
            expected_user_message_template_sha256
            if expected_user_message_template_sha256 is not None
            else frozen_contract["user_message_template_sha256"]
        ),
        "response_specification_sha256": (
            expected_response_specification_sha256
            if expected_response_specification_sha256 is not None
            else frozen_contract["response_specification_sha256"]
        ),
    }
    for key, expected_value in expected_contract.items():
        _require_sha256(expected_value, f"expected {key}")
        if frozen_contract[key] != expected_value:
            raise RubricValidationError(
                f"Prompt-template or response-contract hash mismatch for {key}: "
                f"expected {expected_value}, got {frozen_contract[key]}"
            )

    configuration = ScoringConfiguration(
        schema_version=SCORING_CONFIGURATION_SCHEMA_VERSION,
        canonical_rubric_sha256=actual_rubric_sha256,
        condition_payload_sha256={
            condition: actual_payload_hashes[condition]
            for condition in CONDITIONS
        },
        shuffle_mapping_sha256=canonical_json_sha256(validated_mapping),
        system_instruction_sha256=frozen_contract["system_instruction_sha256"],
        user_message_template_sha256=frozen_contract[
            "user_message_template_sha256"
        ],
        response_specification_sha256=frozen_contract[
            "response_specification_sha256"
        ],
        configuration_sha256="0" * 64,
    )
    config_hash = compute_configuration_sha256(configuration.identity_payload())
    configuration = ScoringConfiguration(
        schema_version=configuration.schema_version,
        canonical_rubric_sha256=configuration.canonical_rubric_sha256,
        condition_payload_sha256=configuration.condition_payload_sha256,
        shuffle_mapping_sha256=configuration.shuffle_mapping_sha256,
        system_instruction_sha256=configuration.system_instruction_sha256,
        user_message_template_sha256=configuration.user_message_template_sha256,
        response_specification_sha256=configuration.response_specification_sha256,
        configuration_sha256=config_hash,
    )
    validate_scoring_configuration(configuration)
    return configuration
