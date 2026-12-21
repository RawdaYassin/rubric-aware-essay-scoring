"""Verified open-weight model specifications for the T04 inference adapter.

The revisions below are immutable Hugging Face commit identifiers obtained from
the public model API on 21 December 2026. No model weights are downloaded by
this module. A revision is a checkpoint identity, not a promise that the
checkpoint fits a particular GPU; fit and throughput must be measured in the
target cloud runtime.

Model-specific chat-template and precision notes are intentionally explicit:

- Qwen3-8B and Qwen3-14B are hybrid-thinking checkpoints. Their chat template
  supports ``enable_thinking=False``; the adapter always uses non-thinking mode.
- Qwen3-30B-A3B-Instruct-2507 is an Instruct-2507 checkpoint. Its template does
  not expose the hybrid thinking switch, so no ``enable_thinking`` argument is
  passed.
- Gemma 3 12B is a multimodal checkpoint that can be loaded as a text-only
  causal LM. Its text path is not reliably FP16-stable on pre-Ampere GPUs, so
  the T4 fallback uses FP32 compute with NF4 weights. This is recorded as a
  compatibility deviation, not hidden.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping

_IMMUTABLE_REVISION = re.compile(r"^[0-9a-f]{40}$")

VERIFIED_AT = "2026-12-21"
VERIFICATION_SOURCE = "https://huggingface.co/api/models/{model_id}"


@dataclass(frozen=True)
class ModelSpec:
    """Immutable model/tokenizer identity plus model-specific runtime policy."""

    key: str
    model_id: str
    revision: str
    tokenizer_revision: str
    role: str
    family: str
    architecture: str
    parameter_count: int
    max_context_tokens: int
    gated: bool
    license: str
    quantization: str
    compute_dtype: str
    fp16_compatible: bool
    attn_implementation: str
    chat_template_style: str
    chat_template_kwargs: Mapping[str, Any] = field(default_factory=dict)
    supports_system_message: bool = True
    default_execution_mode: str = "replica"
    min_gpus: int = 1
    verified_at: str = VERIFIED_AT
    verification_source: str = ""
    notes: str = ""

    def __post_init__(self) -> None:
        for label, value in (
            ("key", self.key),
            ("model_id", self.model_id),
            ("role", self.role),
            ("family", self.family),
            ("architecture", self.architecture),
            ("license", self.license),
            ("quantization", self.quantization),
            ("compute_dtype", self.compute_dtype),
            ("attn_implementation", self.attn_implementation),
            ("chat_template_style", self.chat_template_style),
            ("default_execution_mode", self.default_execution_mode),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{label} must be a nonempty string")
        for label, value in (
            ("revision", self.revision),
            ("tokenizer_revision", self.tokenizer_revision),
        ):
            if not isinstance(value, str) or not _IMMUTABLE_REVISION.fullmatch(value):
                raise ValueError(
                    f"{label} must be an immutable 40-character lowercase "
                    "Hugging Face commit SHA"
                )
        if self.parameter_count <= 0:
            raise ValueError("parameter_count must be positive")
        if self.max_context_tokens <= 0:
            raise ValueError("max_context_tokens must be positive")
        if self.min_gpus < 1:
            raise ValueError("min_gpus must be at least 1")
        if self.default_execution_mode not in {"replica", "shard"}:
            raise ValueError("default_execution_mode must be 'replica' or 'shard'")
        if self.quantization not in {"nf4", "none"}:
            raise ValueError("quantization must be 'nf4' or 'none'")
        if self.compute_dtype not in {"float16", "bfloat16", "float32"}:
            raise ValueError("compute_dtype must be float16, bfloat16 or float32")
        if not isinstance(self.chat_template_kwargs, Mapping):
            raise TypeError("chat_template_kwargs must be a mapping")
        object.__setattr__(
            self,
            "chat_template_kwargs",
            MappingProxyType(dict(self.chat_template_kwargs)),
        )
        source = self.verification_source or VERIFICATION_SOURCE.format(
            model_id=self.model_id
        )
        object.__setattr__(self, "verification_source", source)

    @property
    def enable_thinking(self) -> bool | None:
        value = self.chat_template_kwargs.get("enable_thinking")
        return value if isinstance(value, bool) else None

    def to_public_dict(self) -> dict[str, Any]:
        """Non-sensitive checkpoint and compatibility metadata."""
        return {
            "key": self.key,
            "model_id": self.model_id,
            "revision": self.revision,
            "tokenizer_revision": self.tokenizer_revision,
            "role": self.role,
            "family": self.family,
            "architecture": self.architecture,
            "parameter_count": self.parameter_count,
            "max_context_tokens": self.max_context_tokens,
            "gated": self.gated,
            "license": self.license,
            "quantization": self.quantization,
            "compute_dtype": self.compute_dtype,
            "fp16_compatible": self.fp16_compatible,
            "attn_implementation": self.attn_implementation,
            "chat_template_style": self.chat_template_style,
            "chat_template_kwargs": dict(self.chat_template_kwargs),
            "supports_system_message": self.supports_system_message,
            "default_execution_mode": self.default_execution_mode,
            "min_gpus": self.min_gpus,
            "verified_at": self.verified_at,
            "verification_source": self.verification_source,
            "notes": self.notes,
        }


MODEL_SPECS: dict[str, ModelSpec] = {
    "qwen3-14b": ModelSpec(
        key="qwen3-14b",
        model_id="Qwen/Qwen3-14B",
        revision="40c069824f4251a91eefaf281ebe4c544efd3e18",
        tokenizer_revision="40c069824f4251a91eefaf281ebe4c544efd3e18",
        role="primary",
        family="qwen3",
        architecture="Qwen3ForCausalLM",
        parameter_count=14_768_307_200,
        max_context_tokens=40_960,
        gated=False,
        license="apache-2.0",
        quantization="nf4",
        compute_dtype="float16",
        fp16_compatible=True,
        attn_implementation="sdpa",
        chat_template_style="qwen3_hybrid",
        chat_template_kwargs={"enable_thinking": False},
        default_execution_mode="replica",
        min_gpus=1,
        notes=(
            "Primary confirmatory checkpoint. NF4 weights with FP16 compute are "
            "expected to fit one 15 GiB T4; measured fit and throughput remain "
            "cloud-execution gates. Non-thinking chat template required."
        ),
    ),
    "qwen3-8b": ModelSpec(
        key="qwen3-8b",
        model_id="Qwen/Qwen3-8B",
        revision="b968826d9c46dd6066d109eabc6255188de91218",
        tokenizer_revision="b968826d9c46dd6066d109eabc6255188de91218",
        role="exploratory",
        family="qwen3",
        architecture="Qwen3ForCausalLM",
        parameter_count=8_190_735_360,
        max_context_tokens=40_960,
        gated=False,
        license="apache-2.0",
        quantization="nf4",
        compute_dtype="float16",
        fp16_compatible=True,
        attn_implementation="sdpa",
        chat_template_style="qwen3_hybrid",
        chat_template_kwargs={"enable_thinking": False},
        default_execution_mode="replica",
        min_gpus=1,
        notes=(
            "Smaller same-family comparison. NF4/FP16 is expected to fit one T4; "
            "actual memory and speed must be measured."
        ),
    ),
    "gemma-3-12b-it": ModelSpec(
        key="gemma-3-12b-it",
        model_id="google/gemma-3-12b-it",
        revision="96b6f1eccf38110c56df3a15bffe176da04bfd80",
        tokenizer_revision="96b6f1eccf38110c56df3a15bffe176da04bfd80",
        role="exploratory",
        family="gemma3",
        architecture="Gemma3ForConditionalGeneration",
        parameter_count=12_187_325_040,
        max_context_tokens=131_072,
        gated=True,
        license="gemma",
        quantization="nf4",
        compute_dtype="float32",
        fp16_compatible=False,
        attn_implementation="eager",
        chat_template_style="gemma3",
        chat_template_kwargs={},
        default_execution_mode="replica",
        min_gpus=1,
        notes=(
            "Cross-family comparison. Gated checkpoint: the candidate must accept "
            "the Gemma license and provide an HF token. Text-only loading uses "
            "AutoModelForCausalLM so the vision tower is not loaded. Gemma 3 is "
            "not reliably FP16-stable on pre-Ampere GPUs; the prepared T4 "
            "fallback uses NF4 weights with FP32 compute. This deviation from "
            "FP16 must be approved before confirmatory use."
        ),
    ),
    "qwen3-30b-a3b-instruct-2507": ModelSpec(
        key="qwen3-30b-a3b-instruct-2507",
        model_id="Qwen/Qwen3-30B-A3B-Instruct-2507",
        revision="0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe",
        tokenizer_revision="0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe",
        role="exploratory",
        family="qwen3_moe",
        architecture="Qwen3MoeForCausalLM",
        parameter_count=30_532_122_624,
        max_context_tokens=262_144,
        gated=False,
        license="apache-2.0",
        quantization="nf4",
        compute_dtype="float16",
        fp16_compatible=True,
        attn_implementation="sdpa",
        chat_template_style="qwen3_instruct_2507",
        chat_template_kwargs={},
        default_execution_mode="shard",
        min_gpus=2,
        notes=(
            "MoE comparison. NF4 weights are expected to require both 15 GiB T4s; "
            "the prepared execution mode is layer sharding with device_map=auto. "
            "Instruct-2507 supports non-thinking generation only and its chat "
            "template has no enable_thinking switch."
        ),
    ),
}

MODEL_KEY_BY_ID: dict[str, str] = {
    spec.model_id: spec.key for spec in MODEL_SPECS.values()
}
MODEL_KEY_ALIASES: dict[str, str] = {
    **MODEL_KEY_BY_ID,
    "qwen3-14b-instruct": "qwen3-14b",
    "qwen3-8b-instruct": "qwen3-8b",
    "gemma3-12b-it": "gemma-3-12b-it",
    "qwen3-30b-a3b": "qwen3-30b-a3b-instruct-2507",
}

# Planned integration order: primary first, then same-family, cross-family, MoE.
MODEL_ORDER: tuple[str, ...] = (
    "qwen3-14b",
    "qwen3-8b",
    "gemma-3-12b-it",
    "qwen3-30b-a3b-instruct-2507",
)


def get_model_spec(key_or_id: str) -> ModelSpec:
    """Resolve a registry key, alias or exact Hugging Face model id."""
    if not isinstance(key_or_id, str) or not key_or_id.strip():
        raise ValueError("model key or id must be a nonempty string")
    candidate = key_or_id.strip()
    key = MODEL_KEY_ALIASES.get(candidate, candidate)
    try:
        return MODEL_SPECS[key]
    except KeyError as exc:
        raise KeyError(
            f"Unknown model {key_or_id!r}; choose one of {list(MODEL_ORDER)}"
        ) from exc


def model_specs_public() -> list[dict[str, Any]]:
    """Return public registry records in planned integration order."""
    return [MODEL_SPECS[key].to_public_dict() for key in MODEL_ORDER]
