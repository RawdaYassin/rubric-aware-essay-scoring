"""Hugging Face Transformers inference adapter for the T04 scoring pipeline.

The adapter implements the existing :class:`~aes.backends.base.InferenceBackend`
protocol and deliberately leaves scoring, validation, retry and persistence to
T03 orchestration. Torch/Transformers are imported lazily so the repository's
normal Python 3.14 test environment does not need GPU libraries.

Design rules:

- structured system/user messages are rendered with the checkpoint's own chat
  template; no message is dropped and no model-specific scoring instruction is
  added;
- generated tokens are extracted from the padded input boundary, never decoded
  from the prompt prefix;
- an EOS-terminated response is a success; a response that reaches the token cap
  without EOS is a truncation, never a successful score;
- CUDA OOM and GPU runtime failures are resource failures; template/configuration
  errors are permanent failures; no automatic substitution or retry occurs
  inside the adapter;
- effective model-level generation settings (chat-template hash, non-thinking
  mode, quantization and compute dtype) are bound into the request identity via
  ``GenerationConfig.extra`` and verified before every call.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import math
import time
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping, Sequence

from aes.backends.base import (
    BackendMessage,
    BackendRequest,
    BackendResponse,
    FailureKind,
    GenerationConfig,
    InferenceBackend,
    ModelIdentity,
    permanent_failure,
    resource_failure,
    success_response,
    transient_failure,
    truncation_response,
)
from aes.backends.hf_models import ModelSpec
from aes.canonical_json import canonical_json_sha256, sha256_text

# Fixed, sanitized backend failure codes. Raw exception messages are never
# embedded in a failure message or public record.
HF_TEMPLATE_ERROR = "chat_template_error"
HF_SYSTEM_INSTRUCTION_DROPPED = "system_instruction_dropped"
HF_USER_MESSAGE_DROPPED = "user_message_dropped"
HF_TOKENIZER_ERROR = "tokenizer_error"
HF_CONTEXT_LENGTH_EXCEEDED = "context_length_exceeded"
HF_CONFIGURATION_MISMATCH = "configuration_mismatch"
HF_MODEL_MISMATCH = "model_identity_mismatch"
HF_BATCH_CONFIGURATION_MISMATCH = "batch_configuration_mismatch"
HF_BATCH_REQUEST_MISMATCH = "batch_request_mismatch"
HF_DECODE_ERROR = "decode_error"
HF_GENERATION_ERROR = "generation_error"
HF_GENERATION_INCOMPLETE = "generation_incomplete"
HF_UNEXPECTED_ERROR = "unexpected_backend_error"
HF_CUDA_OOM = "cuda_out_of_memory"
HF_CUDA_ERROR = "cuda_runtime_error"

_FIXED_MESSAGES = {
    HF_TEMPLATE_ERROR: "The model chat template could not render the structured messages",
    HF_SYSTEM_INSTRUCTION_DROPPED: (
        "The model chat template did not preserve the system instruction"
    ),
    HF_USER_MESSAGE_DROPPED: (
        "The model chat template did not preserve the user message"
    ),
    HF_TOKENIZER_ERROR: "The tokenizer could not encode the rendered prompt",
    HF_CONTEXT_LENGTH_EXCEEDED: (
        "The prompt plus generation budget exceeds the model context window"
    ),
    HF_CONFIGURATION_MISMATCH: (
        "The request generation configuration does not match the loaded model runtime"
    ),
    HF_MODEL_MISMATCH: "The request model identity does not match the loaded checkpoint",
    HF_BATCH_CONFIGURATION_MISMATCH: (
        "Batched requests do not share one effective generation configuration"
    ),
    HF_BATCH_REQUEST_MISMATCH: (
        "Batched requests do not share one model identity and configuration"
    ),
    HF_DECODE_ERROR: "Generated tokens could not be decoded",
    HF_GENERATION_ERROR: "Model generation failed",
    HF_GENERATION_INCOMPLETE: (
        "Model generation ended before EOS without reaching the token limit"
    ),
    HF_UNEXPECTED_ERROR: "Unexpected backend failure",
    HF_CUDA_OOM: "CUDA out of memory",
    HF_CUDA_ERROR: "CUDA runtime failure",
}


class HuggingFaceLoadError(RuntimeError):
    """Fixed-code model loading failure; the cause is retained for private logs."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _dependency_versions(torch_module: Any = None) -> dict[str, str | None]:
    versions: dict[str, str | None] = {
        "transformers": _package_version("transformers"),
        "accelerate": _package_version("accelerate"),
        "bitsandbytes": _package_version("bitsandbytes"),
        "tokenizers": _package_version("tokenizers"),
        "safetensors": _package_version("safetensors"),
        "huggingface_hub": _package_version("huggingface-hub"),
        "sentencepiece": _package_version("sentencepiece"),
        "protobuf": _package_version("protobuf"),
    }
    if torch_module is not None:
        versions["torch"] = getattr(torch_module, "__version__", None)
        torch_version = getattr(torch_module, "version", None)
        versions["cuda"] = getattr(torch_version, "cuda", None) if torch_version else None
        versions["cudnn"] = (
            getattr(torch_version, "cudnn", None) if torch_version else None
        )
    return {key: str(value) if value is not None else None for key, value in versions.items()}


def _normalise_device_map(device_map: Any) -> dict[str, Any]:
    if isinstance(device_map, Mapping):
        return {str(key): value for key, value in device_map.items()}
    if device_map is None:
        return {}
    return {"": str(device_map)}


def _gpu_names(
    torch_module: Any, indices: Sequence[int] | None = None
) -> tuple[str, ...]:
    cuda = getattr(torch_module, "cuda", None)
    if cuda is None or not getattr(cuda, "is_available", lambda: False)():
        return ()
    selected = (
        tuple(indices)
        if indices is not None
        else tuple(range(int(cuda.device_count())))
    )
    return tuple(str(cuda.get_device_name(index)) for index in selected)


def _gpu_memory_snapshot(torch_module: Any) -> dict[str, dict[str, int]]:
    """Return per-device PyTorch allocator statistics in bytes."""
    cuda = getattr(torch_module, "cuda", None)
    if cuda is None or not getattr(cuda, "is_available", lambda: False)():
        return {}
    snapshot: dict[str, dict[str, int]] = {}
    for index in range(cuda.device_count()):
        record: dict[str, int] = {}
        for label, function_name in (
            ("allocated_bytes", "memory_allocated"),
            ("reserved_bytes", "memory_reserved"),
            ("max_allocated_bytes", "max_memory_allocated"),
            ("max_reserved_bytes", "max_memory_reserved"),
        ):
            function = getattr(cuda, function_name, None)
            if function is not None:
                try:
                    record[label] = int(function(index))
                except Exception:
                    continue
        snapshot[str(index)] = record
    return snapshot


def _reset_peak_memory(torch_module: Any) -> None:
    cuda = getattr(torch_module, "cuda", None)
    function = getattr(cuda, "reset_peak_memory_stats", None)
    if function is not None:
        function()


@dataclass(frozen=True)
class ModelRuntimeConfig:
    """Effective model-level runtime identity plus environment diagnostics.

    ``identity_payload`` contains only model-level settings that must be equal
    across all three scoring conditions. Device mapping, load time, GPU names and
    dependency versions are recorded separately and deliberately excluded from
    request identity so the same logical request can be processed by either
    replica.
    """

    model_id: str
    model_revision: str
    tokenizer_revision: str
    chat_template_sha256: str
    chat_template_style: str
    enable_thinking: bool | None
    quantization: str
    compute_dtype: str
    attn_implementation: str
    generation_extra: Mapping[str, Any]
    device_map: Mapping[str, Any] = field(default_factory=dict)
    gpu_names: tuple[str, ...] = ()
    gpu_count: int = 0
    load_seconds: float = 0.0
    dependency_versions: Mapping[str, str | None] = field(default_factory=dict)
    load_peak_memory: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for label, value in (
            ("model_id", self.model_id),
            ("model_revision", self.model_revision),
            ("tokenizer_revision", self.tokenizer_revision),
            ("chat_template_sha256", self.chat_template_sha256),
            ("chat_template_style", self.chat_template_style),
            ("quantization", self.quantization),
            ("compute_dtype", self.compute_dtype),
            ("attn_implementation", self.attn_implementation),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{label} must be a nonempty string")
        if not isinstance(self.generation_extra, Mapping):
            raise TypeError("generation_extra must be a mapping")
        object.__setattr__(
            self,
            "generation_extra",
            MappingProxyType(dict(self.generation_extra)),
        )
        object.__setattr__(
            self, "device_map", MappingProxyType(dict(self.device_map))
        )
        object.__setattr__(
            self,
            "dependency_versions",
            MappingProxyType(dict(self.dependency_versions)),
        )
        object.__setattr__(
            self,
            "load_peak_memory",
            MappingProxyType(dict(self.load_peak_memory)),
        )
        if self.load_seconds < 0 or not math.isfinite(self.load_seconds):
            raise ValueError("load_seconds must be finite and nonnegative")

    def identity_payload(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "model_revision": self.model_revision,
            "tokenizer_revision": self.tokenizer_revision,
            "chat_template_sha256": self.chat_template_sha256,
            "chat_template_style": self.chat_template_style,
            "enable_thinking": self.enable_thinking,
            "quantization": self.quantization,
            "compute_dtype": self.compute_dtype,
            "attn_implementation": self.attn_implementation,
            "generation_extra": dict(self.generation_extra),
        }

    def configuration_sha256(self) -> str:
        return canonical_json_sha256(self.identity_payload())

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.identity_payload(),
            "configuration_sha256": self.configuration_sha256(),
            "device_map": dict(self.device_map),
            "gpu_names": list(self.gpu_names),
            "gpu_count": self.gpu_count,
            "load_seconds": self.load_seconds,
            "dependency_versions": dict(self.dependency_versions),
            "load_peak_memory": dict(self.load_peak_memory),
        }


def _tensor_rows(value: Any) -> list[list[int]]:
    """Convert a tensor/array/list of token ids into nested Python lists."""
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, list):
        if value and isinstance(value[0], list):
            return [[int(token) for token in row] for row in value]
        return [[int(token) for token in value]]
    raise TypeError("token ids must be a tensor or a nested list")


def _normalise_token_ids(value: Any) -> tuple[int, ...]:
    if value is None:
        return ()
    if isinstance(value, bool):
        raise TypeError("token id must not be boolean")
    if isinstance(value, int):
        return (value,)
    if isinstance(value, (list, tuple, set)):
        return tuple(int(item) for item in value)
    raise TypeError("token ids must be an integer or an integer sequence")


def render_chat_prompt(
    messages: Sequence[BackendMessage],
    tokenizer: Any,
    *,
    chat_template_kwargs: Mapping[str, Any] | None = None,
) -> str:
    """Render structured messages with the checkpoint's native chat template."""
    rendered = tokenizer.apply_chat_template(
        [message.to_dict() for message in messages],
        tokenize=False,
        add_generation_prompt=True,
        **dict(chat_template_kwargs or {}),
    )
    if not isinstance(rendered, str) or not rendered.strip():
        raise ValueError("chat template returned an empty prompt")
    return rendered


def _classify_exception(exc: BaseException) -> str:
    """Map an exception to a fixed failure code without exposing its message."""
    name = type(exc).__name__
    text = str(exc).casefold()
    if name in {"OutOfMemoryError", "CudaError"} or "out of memory" in text:
        return HF_CUDA_OOM
    if any(
        marker in text
        for marker in (
            "cuda error",
            "device-side assert",
            "illegal memory access",
            "cublas",
            "cudnn",
        )
    ):
        return HF_CUDA_ERROR
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return "transport_error"
    if isinstance(exc, (ValueError, TypeError, KeyError, IndexError)):
        return HF_PERMANENT_ERROR
    return HF_UNEXPECTED_ERROR


HF_PERMANENT_ERROR = "permanent_request_error"


class HuggingFaceBackend(InferenceBackend):
    """Single-request and batched Transformers adapter over an injected model."""

    def __init__(
        self,
        *,
        spec: ModelSpec,
        model: Any,
        tokenizer: Any,
        runtime_config: ModelRuntimeConfig,
        torch_module: Any | None = None,
        backend_id: str | None = None,
        require_generation_binding: bool = True,
    ) -> None:
        if not isinstance(spec, ModelSpec):
            raise TypeError("spec must be a ModelSpec")
        if not isinstance(runtime_config, ModelRuntimeConfig):
            raise TypeError("runtime_config must be a ModelRuntimeConfig")
        if runtime_config.model_id != spec.model_id:
            raise ValueError("runtime config model_id does not match the model spec")
        if runtime_config.model_revision != spec.revision:
            raise ValueError("runtime config revision does not match the model spec")
        if runtime_config.tokenizer_revision != spec.tokenizer_revision:
            raise ValueError(
                "runtime config tokenizer revision does not match the model spec"
            )
        chat_template = getattr(tokenizer, "chat_template", None)
        if not isinstance(chat_template, str) or not chat_template.strip():
            chat_template = getattr(tokenizer, "default_chat_template", None)
        if not isinstance(chat_template, str) or not chat_template.strip():
            raise ValueError("tokenizer does not expose a chat template")
        if sha256_text(chat_template) != runtime_config.chat_template_sha256:
            raise ValueError("runtime chat-template hash does not match tokenizer")
        self.spec = spec
        self.model = model
        self.tokenizer = tokenizer
        self.runtime_config = runtime_config
        self._torch = torch_module
        self._require_generation_binding = bool(require_generation_binding)
        self._chat_template = chat_template
        self._backend_id = backend_id or (
            f"hf.transformers.{spec.key}.{spec.revision[:12]}"
        )
        self._generation_extra = MappingProxyType(dict(runtime_config.generation_extra))
        if getattr(tokenizer, "padding_side", None) != "left":
            try:
                tokenizer.padding_side = "left"
            except Exception as exc:
                raise ValueError(
                    "tokenizer must allow left padding for decoder-only batching"
                ) from exc
        self._device = getattr(model, "device", None)
        self._pad_token_id = self._resolve_pad_token_id()
        self._eos_token_ids = self._resolve_eos_token_ids()
        self._generation_call_count = 0

    @property
    def backend_id(self) -> str:
        return self._backend_id

    @property
    def generation_call_count(self) -> int:
        return self._generation_call_count

    def reset_peak_memory(self) -> None:
        """Reset PyTorch allocator peaks for inference-only memory tracking."""
        if self._torch is not None:
            _reset_peak_memory(self._torch)

    def memory_snapshot(self) -> dict[str, dict[str, int]]:
        """Return allocator statistics for the loaded backend."""
        if self._torch is None:
            return {}
        return _gpu_memory_snapshot(self._torch)


    def generation_config(
        self,
        *,
        max_new_tokens: int = 1024,
        repetition_penalty: float = 1.0,
        seed: int = 42,
    ) -> GenerationConfig:
        """Return the effective configuration that must be identical per model."""
        return GenerationConfig(
            do_sample=False,
            seed=seed,
            max_new_tokens=max_new_tokens,
            repetition_penalty=repetition_penalty,
            extra=dict(self._generation_extra),
        )

    def _resolve_pad_token_id(self) -> int | None:
        tokenizer_pad = getattr(self.tokenizer, "pad_token_id", None)
        if tokenizer_pad is not None:
            return int(tokenizer_pad)
        generation_config = getattr(self.model, "generation_config", None)
        model_pad = getattr(generation_config, "pad_token_id", None)
        if model_pad is not None:
            return int(model_pad)
        eos = self._resolve_eos_token_ids()
        return eos[0] if eos else None

    def _resolve_eos_token_ids(self) -> tuple[int, ...]:
        """Union EOS ids from model generation config and tokenizer.

        Some checkpoints expose a multi-token EOS list only on the model
        generation config while others list additional stop tokens only on the
        tokenizer. Stopping on any configured EOS avoids decoding control
        tokens as response text and avoids a false truncation at the cap.
        """
        generation_config = getattr(self.model, "generation_config", None)
        candidates = (
            getattr(generation_config, "eos_token_id", None),
            getattr(self.tokenizer, "eos_token_id", None),
        )
        ordered: list[int] = []
        for value in candidates:
            for token in _normalise_token_ids(value):
                if token not in ordered:
                    ordered.append(token)
        return tuple(ordered)

    def _get_torch(self) -> Any:
        if self._torch is None:
            self._torch = importlib.import_module("torch")
        return self._torch

    def _failure(
        self,
        code: str,
        *,
        metadata: Mapping[str, Any] | None = None,
        latency_seconds: float | None = None,
    ) -> BackendResponse:
        kind = FailureKind.RESOURCE if code in {HF_CUDA_OOM, HF_CUDA_ERROR} else FailureKind.PERMANENT
        message = _FIXED_MESSAGES.get(code, "Backend request failed")
        kwargs: dict[str, Any] = {
            "latency_seconds": latency_seconds,
            "metadata": metadata or {},
        }
        if kind is FailureKind.RESOURCE:
            return resource_failure(code, message, **kwargs)
        if code == "transport_error":
            return transient_failure(code, message, **kwargs)
        return permanent_failure(code, message, **kwargs)

    def _verify_request(self, request: BackendRequest) -> BackendResponse | None:
        if not isinstance(request, BackendRequest):
            return self._failure(HF_PERMANENT_ERROR)
        if request.model.model_id != self.spec.model_id:
            return self._failure(HF_MODEL_MISMATCH)
        if request.model.revision != self.spec.revision:
            return self._failure(HF_MODEL_MISMATCH)
        generation = request.generation
        if generation.do_sample is not False:
            return self._failure(HF_CONFIGURATION_MISMATCH)
        if generation.temperature is not None or generation.top_p is not None:
            return self._failure(HF_CONFIGURATION_MISMATCH)
        if self._require_generation_binding:
            if dict(generation.extra) != dict(self._generation_extra):
                return self._failure(HF_CONFIGURATION_MISMATCH)
        return None

    def _base_metadata(self, *, batch_size: int) -> dict[str, Any]:
        return {
            "backend": "transformers",
            "model_id": self.spec.model_id,
            "model_revision": self.spec.revision,
            "tokenizer_revision": self.spec.tokenizer_revision,
            "runtime_configuration_sha256": self.runtime_config.configuration_sha256(),
            "chat_template_sha256": self.runtime_config.chat_template_sha256,
            "chat_template_style": self.runtime_config.chat_template_style,
            "enable_thinking": self.runtime_config.enable_thinking,
            "quantization": self.runtime_config.quantization,
            "compute_dtype": self.runtime_config.compute_dtype,
            "attn_implementation": self.runtime_config.attn_implementation,
            "device_map": dict(self.runtime_config.device_map),
            "gpu_names": list(self.runtime_config.gpu_names),
            "batch_size": batch_size,
            "transformers_version": self.runtime_config.dependency_versions.get(
                "transformers"
            ),
            "torch_version": self.runtime_config.dependency_versions.get("torch"),
        }

    def _render_and_validate(
        self, request: BackendRequest
    ) -> tuple[str | None, BackendResponse | None]:
        try:
            rendered = render_chat_prompt(
                request.messages,
                self.tokenizer,
                chat_template_kwargs=self.spec.chat_template_kwargs,
            )
        except Exception as exc:
            metadata = self._base_metadata(batch_size=1)
            metadata["exception_type"] = type(exc).__name__
            return None, self._failure(HF_TEMPLATE_ERROR, metadata=metadata)
        system_content = request.messages[0].content
        user_content = request.messages[1].content
        if system_content not in rendered:
            return None, self._failure(HF_SYSTEM_INSTRUCTION_DROPPED)
        if user_content not in rendered:
            return None, self._failure(HF_USER_MESSAGE_DROPPED)
        return rendered, None

    def _encode(self, rendered: Sequence[str], *, batch: bool) -> tuple[Any, Any, Any]:
        kwargs: dict[str, Any] = {
            "return_tensors": "pt",
            "truncation": False,
            "add_special_tokens": False,
        }
        if batch:
            kwargs["padding"] = True
        else:
            kwargs["padding"] = False
        encoded = self.tokenizer(rendered if batch else rendered[0], **kwargs)
        input_ids = encoded["input_ids"]
        attention_mask = encoded["attention_mask"]
        return encoded, input_ids, attention_mask

    def _generate_tensors(
        self,
        encoded: Mapping[str, Any],
        *,
        generation: GenerationConfig,
        torch_module: Any,
    ) -> Any:
        if hasattr(torch_module, "manual_seed"):
            torch_module.manual_seed(generation.seed)
        cuda = getattr(torch_module, "cuda", None)
        if cuda is not None and getattr(cuda, "is_available", lambda: False)():
            seed_all = getattr(cuda, "manual_seed_all", None)
            if seed_all is not None:
                seed_all(generation.seed)
        inputs = {
            key: value.to(self._device) if self._device is not None else value
            for key, value in encoded.items()
        }
        kwargs: dict[str, Any] = {
            "do_sample": False,
            "max_new_tokens": generation.max_new_tokens,
            "repetition_penalty": generation.repetition_penalty,
            "use_cache": True,
        }
        if self._pad_token_id is not None:
            kwargs["pad_token_id"] = self._pad_token_id
        if self._eos_token_ids:
            kwargs["eos_token_id"] = (
                self._eos_token_ids[0]
                if len(self._eos_token_ids) == 1
                else list(self._eos_token_ids)
            )
        inference_mode = getattr(torch_module, "inference_mode", None)
        if inference_mode is None:
            outputs = self.model.generate(**inputs, **kwargs)
        else:
            with inference_mode():
                outputs = self.model.generate(**inputs, **kwargs)
        self._generation_call_count += 1
        return outputs

    def _decode_generated(
        self,
        generated: Sequence[int],
        *,
        max_new_tokens: int,
    ) -> tuple[str, int, bool, bool, str]:
        eos_positions = [
            index
            for index, token in enumerate(generated)
            if int(token) in self._eos_token_ids
        ]
        end = eos_positions[0] + 1 if eos_positions else len(generated)
        tokens = [int(token) for token in generated[:end]]
        eos_reached = bool(eos_positions)
        truncated = not eos_reached and len(tokens) >= max_new_tokens
        if not eos_reached and not truncated:
            finish_reason = "incomplete"
        else:
            finish_reason = "length" if truncated else "stop"
        text = self.tokenizer.decode(
            tokens,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        if not isinstance(text, str):
            raise TypeError("tokenizer.decode did not return text")
        return text, len(tokens), eos_reached, truncated, finish_reason

    def generate(self, request: BackendRequest) -> BackendResponse:
        return self.generate_batch([request])[0]

    def generate_batch(
        self, requests: Sequence[BackendRequest]
    ) -> list[BackendResponse]:
        requests = list(requests)
        if not requests:
            raise ValueError("generate_batch requires at least one request")
        batch_size = len(requests)
        verified = [self._verify_request(request) for request in requests]
        if any(failure is not None for failure in verified):
            if batch_size == 1:
                return [verified[0]]  # type: ignore[list-item]
            return [
                self._failure(
                    HF_BATCH_REQUEST_MISMATCH,
                    metadata=self._base_metadata(batch_size=batch_size),
                )
                for _ in requests
            ]
        generation_hashes = {
            request.generation.configuration_sha256() for request in requests
        }
        if len(generation_hashes) != 1:
            return [
                self._failure(
                    HF_BATCH_CONFIGURATION_MISMATCH,
                    metadata=self._base_metadata(batch_size=batch_size),
                )
                for _ in requests
            ]
        generation = requests[0].generation
        max_new_tokens = generation.max_new_tokens

        started = time.perf_counter()
        rendered_prompts: list[str] = []
        for request in requests:
            rendered, failure = self._render_and_validate(request)
            if failure is not None or rendered is None:
                if batch_size == 1:
                    return [failure]  # type: ignore[list-item]
                return [
                    self._failure(
                        HF_BATCH_REQUEST_MISMATCH,
                        metadata=self._base_metadata(batch_size=batch_size),
                    )
                    for _ in requests
                ]
            rendered_prompts.append(rendered)
        tokenization_started = time.perf_counter()
        try:
            encoded, input_ids, attention_mask = self._encode(
                rendered_prompts, batch=batch_size > 1
            )
            input_rows = _tensor_rows(input_ids)
            mask_rows = _tensor_rows(attention_mask)
        except Exception as exc:
            metadata = self._base_metadata(batch_size=batch_size)
            metadata["exception_type"] = type(exc).__name__
            failure = self._failure(
                HF_TOKENIZER_ERROR,
                metadata=metadata,
                latency_seconds=time.perf_counter() - started,
            )
            return [failure for _ in requests]
        tokenization_seconds = time.perf_counter() - tokenization_started
        if len(input_rows) != batch_size or len(mask_rows) != batch_size:
            return [
                self._failure(
                    HF_TOKENIZER_ERROR,
                    metadata=self._base_metadata(batch_size=batch_size),
                )
                for _ in requests
            ]
        padded_length = len(input_rows[0])
        if any(len(row) != padded_length for row in input_rows):
            return [
                self._failure(
                    HF_TOKENIZER_ERROR,
                    metadata=self._base_metadata(batch_size=batch_size),
                )
                for _ in requests
            ]
        input_lengths = [sum(row) for row in mask_rows]
        if any(
            input_length + max_new_tokens > self.spec.max_context_tokens
            for input_length in input_lengths
        ):
            return [
                self._failure(
                    HF_CONTEXT_LENGTH_EXCEEDED,
                    metadata=self._base_metadata(batch_size=batch_size),
                )
                for _ in requests
            ]

        torch_module = self._get_torch()
        generate_started = time.perf_counter()
        try:
            outputs = self._generate_tensors(
                encoded, generation=generation, torch_module=torch_module
            )
        except (KeyboardInterrupt, SystemExit, GeneratorExit):
            raise
        except Exception as exc:
            elapsed = time.perf_counter() - started
            code = _classify_exception(exc)
            metadata = self._base_metadata(batch_size=batch_size)
            metadata.update(
                {
                    "exception_type": type(exc).__name__,
                    "tokenization_seconds": tokenization_seconds,
                    "batch_latency_seconds": elapsed,
                }
            )
            failure = self._failure(code, metadata=metadata, latency_seconds=elapsed)
            return [failure for _ in requests]
        generate_seconds = time.perf_counter() - generate_started

        if hasattr(outputs, "sequences"):
            outputs = outputs.sequences
        try:
            output_rows = _tensor_rows(outputs)
        except Exception as exc:
            metadata = self._base_metadata(batch_size=batch_size)
            metadata["exception_type"] = type(exc).__name__
            failure = self._failure(
                HF_GENERATION_ERROR,
                metadata=metadata,
                latency_seconds=time.perf_counter() - started,
            )
            return [failure for _ in requests]
        if len(output_rows) != batch_size:
            return [
                self._failure(
                    HF_GENERATION_ERROR,
                    metadata=self._base_metadata(batch_size=batch_size),
                )
                for _ in requests
            ]

        decode_started = time.perf_counter()
        responses: list[BackendResponse] = []
        for index, output_row in enumerate(output_rows):
            if len(output_row) < padded_length:
                responses.append(
                    self._failure(
                        HF_GENERATION_ERROR,
                        metadata=self._base_metadata(batch_size=batch_size),
                    )
                )
                continue
            generated = output_row[padded_length:]
            try:
                text, output_tokens, eos_reached, truncated, finish_reason = (
                    self._decode_generated(
                        generated, max_new_tokens=max_new_tokens
                    )
                )
            except Exception as exc:
                metadata = self._base_metadata(batch_size=batch_size)
                metadata["exception_type"] = type(exc).__name__
                responses.append(
                    self._failure(
                        HF_DECODE_ERROR,
                        metadata=metadata,
                        latency_seconds=time.perf_counter() - started,
                    )
                )
                continue
            decode_seconds = time.perf_counter() - decode_started
            elapsed = time.perf_counter() - started
            metadata = self._base_metadata(batch_size=batch_size)
            metadata.update(
                {
                    "input_tokens": input_lengths[index],
                    "padded_input_tokens": padded_length,
                    "output_tokens": output_tokens,
                    "eos_reached": eos_reached,
                    "truncated": truncated,
                    "max_new_tokens": max_new_tokens,
                    "tokenization_seconds": tokenization_seconds,
                    "generate_seconds": generate_seconds,
                    "decode_seconds": decode_seconds,
                    "batch_latency_seconds": elapsed if batch_size > 1 else None,
                    "generated_token_ids_sha256": sha256_text(
                        ",".join(str(token) for token in generated)
                    ),
                }
            )
            latency = elapsed if batch_size == 1 else None
            if truncated:
                responses.append(
                    truncation_response(
                        text,
                        input_tokens=input_lengths[index],
                        output_tokens=output_tokens,
                        latency_seconds=latency,
                        finish_reason=finish_reason,
                        metadata=metadata,
                    )
                )
            elif not eos_reached:
                responses.append(
                    self._failure(
                        HF_GENERATION_INCOMPLETE,
                        metadata=metadata,
                        latency_seconds=elapsed,
                    )
                )
            else:
                responses.append(
                    success_response(
                        text,
                        input_tokens=input_lengths[index],
                        output_tokens=output_tokens,
                        latency_seconds=latency,
                        finish_reason=finish_reason,
                        metadata=metadata,
                    )
                )
        return responses


def _dtype_keyword(transformers_module: Any) -> str:
    version = str(getattr(transformers_module, "__version__", "4"))
    major = version.split(".", 1)[0]
    try:
        return "dtype" if int(major) >= 5 else "torch_dtype"
    except ValueError:
        return "torch_dtype"


def load_huggingface_backend(
    spec: ModelSpec,
    *,
    gpu_ids: Sequence[int] = (0,),
    execution_mode: str | None = None,
    compute_dtype: str | None = None,
    quantization: str | None = None,
    attn_implementation: str | None = None,
    max_memory_gib: float = 14.0,
    cache_dir: str | None = None,
    local_files_only: bool = False,
    hf_token: str | None = None,
    require_generation_binding: bool = True,
) -> HuggingFaceBackend:
    """Load a pinned checkpoint and return the adapter.

    This function must be called only in a GPU cloud runtime. It never runs as
    part of local unit tests and never downloads weights during repository
    validation.
    """
    if not isinstance(spec, ModelSpec):
        raise TypeError("spec must be a ModelSpec")
    mode = execution_mode or spec.default_execution_mode
    if mode not in {"replica", "shard"}:
        raise HuggingFaceLoadError(
            "invalid_execution_mode", "execution mode must be replica or shard"
        )
    try:
        gpu_ids = tuple(int(index) for index in gpu_ids)
    except (TypeError, ValueError) as exc:
        raise HuggingFaceLoadError(
            "invalid_gpu_selection", "GPU indices must be integers"
        ) from exc
    if not gpu_ids:
        raise HuggingFaceLoadError("invalid_gpu_selection", "at least one GPU is required")
    if any(index < 0 for index in gpu_ids) or len(set(gpu_ids)) != len(gpu_ids):
        raise HuggingFaceLoadError(
            "invalid_gpu_selection",
            "GPU indices must be unique nonnegative visible-device indices",
        )
    if mode == "replica" and len(gpu_ids) != 1:
        raise HuggingFaceLoadError(
            "invalid_gpu_selection",
            "replica mode requires exactly one visible GPU per worker",
        )
    if mode == "shard" and len(gpu_ids) < 2:
        raise HuggingFaceLoadError(
            "insufficient_gpus", "shard mode requires at least two visible GPUs"
        )

    try:
        torch_module = importlib.import_module("torch")
    except ImportError as exc:
        raise HuggingFaceLoadError(
            "torch_unavailable", "PyTorch is not installed in this environment"
        ) from exc
    try:
        transformers_module = importlib.import_module("transformers")
    except ImportError as exc:
        raise HuggingFaceLoadError(
            "transformers_unavailable",
            "Transformers is not installed in this environment",
        ) from exc

    cuda = getattr(torch_module, "cuda", None)
    if cuda is None or not cuda.is_available():
        raise HuggingFaceLoadError(
            "cuda_unavailable", "CUDA is not available in this runtime"
        )
    visible_count = int(cuda.device_count())
    if visible_count < len(gpu_ids) or any(
        index >= visible_count for index in gpu_ids
    ):
        raise HuggingFaceLoadError(
            "insufficient_gpus",
            f"requested GPU indices {list(gpu_ids)} but only {visible_count} visible",
        )

    selected_compute = compute_dtype or spec.compute_dtype
    if selected_compute not in {"float16", "bfloat16", "float32"}:
        raise HuggingFaceLoadError(
            "unsupported_compute_dtype",
            "compute dtype must be float16, bfloat16 or float32",
        )
    if selected_compute == "float16" and not spec.fp16_compatible:
        raise HuggingFaceLoadError(
            "fp16_incompatible",
            "this checkpoint is not FP16-stable on the target GPU; use its documented compute dtype",
        )
    if selected_compute == "bfloat16":
        support = getattr(cuda, "is_bf16_supported", None)
        if support is not None and not support():
            raise HuggingFaceLoadError(
                "bfloat16_unsupported",
                "this GPU does not support bfloat16 compute",
            )
    selected_quantization = quantization or spec.quantization
    if selected_quantization not in {"nf4", "none"}:
        raise HuggingFaceLoadError(
            "unsupported_quantization", "quantization must be nf4 or none"
        )
    selected_attn = attn_implementation or spec.attn_implementation

    _reset_peak_memory(torch_module)
    load_started = time.perf_counter()
    tokenizer = None
    model = None
    try:
        AutoTokenizer = transformers_module.AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(
            spec.model_id,
            revision=spec.tokenizer_revision,
            trust_remote_code=False,
            use_fast=True,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
            token=hf_token,
        )
        if getattr(tokenizer, "pad_token_id", None) is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"
        chat_template = getattr(tokenizer, "chat_template", None)
        if not isinstance(chat_template, str) or not chat_template.strip():
            chat_template = getattr(tokenizer, "default_chat_template", None)
        if not isinstance(chat_template, str) or not chat_template.strip():
            raise HuggingFaceLoadError(
                "chat_template_missing",
                "the tokenizer does not expose a chat template",
            )
        chat_template_sha256 = sha256_text(chat_template)

        model_kwargs: dict[str, Any] = {
            "revision": spec.revision,
            "trust_remote_code": False,
            "cache_dir": cache_dir,
            "local_files_only": local_files_only,
            "token": hf_token,
            "low_cpu_mem_usage": True,
            "attn_implementation": selected_attn,
            _dtype_keyword(transformers_module): getattr(
                torch_module, selected_compute
            ),
        }
        if mode == "replica":
            model_kwargs["device_map"] = {"": gpu_ids[0]}
        else:
            model_kwargs["device_map"] = "auto"
            model_kwargs["max_memory"] = {
                index: f"{max_memory_gib}GiB" for index in gpu_ids
            }
        if selected_quantization == "nf4":
            try:
                BitsAndBytesConfig = transformers_module.BitsAndBytesConfig
            except AttributeError as exc:
                raise HuggingFaceLoadError(
                    "bitsandbytes_unavailable",
                    "Transformers does not expose BitsAndBytesConfig",
                ) from exc
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=getattr(torch_module, selected_compute),
                bnb_4bit_use_double_quant=True,
            )
        AutoModelForCausalLM = transformers_module.AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(spec.model_id, **model_kwargs)
        model.eval()
        if getattr(model, "generation_config", None) is not None:
            model.generation_config.do_sample = False
        hf_device_map = _normalise_device_map(getattr(model, "hf_device_map", None))
        if any(
            str(value).casefold() in {"cpu", "disk"}
            for value in hf_device_map.values()
        ):
            raise HuggingFaceLoadError(
                "cpu_offload_detected",
                "the checkpoint did not fit fully in GPU memory and would offload",
            )
    except HuggingFaceLoadError:
        raise
    except Exception as exc:
        text = str(exc).casefold()
        if any(marker in text for marker in ("gated", "401", "403", "access")):
            code = "gated_access_denied"
            message = (
                "the checkpoint is gated; accept its license and provide an HF token"
            )
        elif "out of memory" in text:
            code = "load_out_of_memory"
            message = "the checkpoint could not be loaded into the available GPU memory"
        else:
            code = "model_load_failed"
            message = "the checkpoint could not be loaded with the requested settings"
        raise HuggingFaceLoadError(code, message) from exc

    load_seconds = time.perf_counter() - load_started
    dependency_versions = _dependency_versions(torch_module)
    device_map = _normalise_device_map(getattr(model, "hf_device_map", None))
    if mode == "replica" and not device_map:
        device_map = {"": gpu_ids[0]}
    generation_extra = {
        "enable_thinking": spec.enable_thinking,
        "chat_template_sha256": chat_template_sha256,
        "chat_template_style": spec.chat_template_style,
        "quantization": selected_quantization,
        "compute_dtype": selected_compute,
        "attn_implementation": selected_attn,
    }
    runtime_config = ModelRuntimeConfig(
        model_id=spec.model_id,
        model_revision=spec.revision,
        tokenizer_revision=spec.tokenizer_revision,
        chat_template_sha256=chat_template_sha256,
        chat_template_style=spec.chat_template_style,
        enable_thinking=spec.enable_thinking,
        quantization=selected_quantization,
        compute_dtype=selected_compute,
        attn_implementation=selected_attn,
        generation_extra=generation_extra,
        device_map=device_map,
        gpu_names=_gpu_names(torch_module, gpu_ids),
        gpu_count=len(gpu_ids),
        load_seconds=load_seconds,
        dependency_versions=dependency_versions,
        load_peak_memory=_gpu_memory_snapshot(torch_module),
    )
    return HuggingFaceBackend(
        spec=spec,
        model=model,
        tokenizer=tokenizer,
        runtime_config=runtime_config,
        torch_module=torch_module,
        require_generation_binding=require_generation_binding,
    )


def reset_inference_peak_memory(backend: HuggingFaceBackend) -> None:
    """Reset allocator peaks after loading so inference memory can be measured."""
    if backend._torch is not None:  # noqa: SLF001 - explicit benchmark utility
        _reset_peak_memory(backend._torch)


def inference_memory_snapshot(backend: HuggingFaceBackend) -> dict[str, dict[str, int]]:
    """Return current and peak allocator statistics for the loaded backend."""
    if backend._torch is None:  # noqa: SLF001
        return {}
    return _gpu_memory_snapshot(backend._torch)
