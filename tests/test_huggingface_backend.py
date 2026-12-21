"""Local mocked tests for the T04 Hugging Face adapter and model registry.

No model weights, CUDA libraries or network calls are used. Fake tokenizer,
model and Torch objects exercise chat-template rendering, token extraction,
left-padding masks, EOS vs truncation, failure classification, sanitized
diagnostics, effective configuration identity and fixed prompt integrity.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

import pytest

from aes.backends.base import (
    BackendMessage,
    BackendRequest,
    BackendResponse,
    ExecutionStatus,
    FailureKind,
    GenerationConfig,
    ModelIdentity,
    messages_from_dicts,
)
from aes.backends.hf_models import (
    MODEL_ORDER,
    MODEL_SPECS,
    get_model_spec,
    model_specs_public,
)
from aes.backends.huggingface import (
    HF_BATCH_CONFIGURATION_MISMATCH,
    HF_BATCH_REQUEST_MISMATCH,
    HF_CONFIGURATION_MISMATCH,
    HF_CONTEXT_LENGTH_EXCEEDED,
    HF_CUDA_ERROR,
    HF_CUDA_OOM,
    HF_DECODE_ERROR,
    HF_GENERATION_INCOMPLETE,
    HF_MODEL_MISMATCH,
    HF_PERMANENT_ERROR,
    HF_SYSTEM_INSTRUCTION_DROPPED,
    HF_TEMPLATE_ERROR,
    HF_TOKENIZER_ERROR,
    HF_USER_MESSAGE_DROPPED,
    HuggingFaceBackend,
    HuggingFaceLoadError,
    ModelRuntimeConfig,
    load_huggingface_backend,
    render_chat_prompt,
)
from aes.benchmark.plan import SyntheticOnlyViolation
from aes.benchmark.synthetic import (
    build_synthetic_context,
    verify_synthetic_prompt_integrity,
)
from aes.canonical_json import sha256_text
from aes.prompts.builder import build_prompt, verify_prompt_condition_parity
from aes.prompts.templates import SYSTEM_INSTRUCTION


class FakeTensor:
    def __init__(self, rows: Sequence[Sequence[int]]) -> None:
        self.rows = [[int(value) for value in row] for row in rows]
        self.device: Any = None

    def tolist(self) -> list[list[int]]:
        return [list(row) for row in self.rows]

    def to(self, device: Any) -> "FakeTensor":
        self.device = device
        return self


class FakeTokenizer:
    """Deterministic whitespace tokenizer with native-style chat rendering."""

    def __init__(
        self,
        spec: Any,
        *,
        preserve_system: bool = True,
        preserve_user: bool = True,
        template_error: bool = False,
        encode_error: bool = False,
        decode_error: bool = False,
    ) -> None:
        self.spec = spec
        self.chat_template = (
            "{% if enable_thinking is defined %}think={{ enable_thinking }}{% endif %}"
            " system={{ messages[0]['content'] }} user={{ messages[1]['content'] }}"
        )
        self.pad_token_id = 0
        self.eos_token_id = 2
        self.eos_token = "</s>"
        self.pad_token = "<pad>"
        self.padding_side: str | None = None
        self.preserve_system = preserve_system
        self.preserve_user = preserve_user
        self.template_error = template_error
        self.encode_error = encode_error
        self.decode_error = decode_error
        self.vocab: dict[str, int] = {}
        self.inverse: dict[int, str] = {}
        self.template_calls: list[dict[str, Any]] = []
        self.encode_calls: list[dict[str, Any]] = []
        self.decode_calls: list[dict[str, Any]] = []

    def ids_for_text(self, text: str) -> list[int]:
        ids: list[int] = []
        for word in text.split():
            if word not in self.vocab:
                token_id = len(self.vocab) + 10
                self.vocab[word] = token_id
                self.inverse[token_id] = word
            ids.append(self.vocab[word])
        return ids

    def apply_chat_template(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        tokenize: bool,
        add_generation_prompt: bool,
        **kwargs: Any,
    ) -> str:
        self.template_calls.append(
            {
                "messages": [dict(message) for message in messages],
                "tokenize": tokenize,
                "add_generation_prompt": add_generation_prompt,
                "kwargs": dict(kwargs),
            }
        )
        if self.template_error:
            raise ValueError("raw template failure with SECRET prompt content")
        if tokenize:
            raise AssertionError("adapter must request rendered text")
        system_content = messages[0]["content"]
        user_content = messages[1]["content"]
        rendered_system = (
            system_content if self.preserve_system else "SYSTEM OMITTED"
        )
        rendered_user = user_content if self.preserve_user else "USER OMITTED"
        pieces = [
            f"<system>{rendered_system}</system>",
            f"<user>{rendered_user}</user>",
            "<assistant>",
        ]
        if "enable_thinking" in kwargs:
            pieces.append(f"thinking={kwargs['enable_thinking']}")
        return " ".join(pieces)

    def __call__(
        self,
        text: str | Sequence[str],
        *,
        return_tensors: str,
        truncation: bool,
        add_special_tokens: bool,
        padding: bool,
    ) -> dict[str, Any]:
        if self.encode_error:
            raise ValueError("raw tokenizer failure with SECRET content")
        if return_tensors != "pt":
            raise AssertionError("adapter must request PyTorch tensors")
        if truncation is not False:
            raise AssertionError("adapter must never truncate the essay prompt")
        if add_special_tokens is not False:
            raise AssertionError("chat template already contains special tokens")
        texts = [text] if isinstance(text, str) else list(text)
        self.encode_calls.append(
            {
                "texts": list(texts),
                "truncation": truncation,
                "padding": padding,
            }
        )
        rows = [self.ids_for_text(one) or [10] for one in texts]
        max_length = max(len(row) for row in rows)
        if padding:
            if self.padding_side not in {None, "left"}:
                raise AssertionError("expected left padding for decoder-only batching")
            self.padding_side = "left"
            padded: list[list[int]] = []
            masks: list[list[int]] = []
            for row in rows:
                pad_count = max_length - len(row)
                padded.append([self.pad_token_id] * pad_count + row)
                masks.append([0] * pad_count + [1] * len(row))
        else:
            if len({len(row) for row in rows}) != 1:
                raise AssertionError("unpadded batch rows must share a length")
            padded = [list(row) for row in rows]
            masks = [[1] * len(row) for row in rows]
        return {
            "input_ids": FakeTensor(padded),
            "attention_mask": FakeTensor(masks),
        }

    def decode(
        self,
        token_ids: Sequence[int],
        *,
        skip_special_tokens: bool,
        clean_up_tokenization_spaces: bool,
    ) -> str:
        if self.decode_error:
            raise ValueError("raw decode failure with SECRET content")
        if clean_up_tokenization_spaces is not False:
            raise AssertionError("tokenization spaces must not be rewritten")
        self.decode_calls.append(
            {
                "token_ids": [int(token) for token in token_ids],
                "skip_special_tokens": skip_special_tokens,
            }
        )
        words: list[str] = []
        for token_id in token_ids:
            if skip_special_tokens and int(token_id) in {0, 2}:
                continue
            try:
                words.append(self.inverse[int(token_id)])
            except KeyError as exc:
                raise ValueError("unknown token") from exc
        return " ".join(words)


class FakeModel:
    def __init__(
        self,
        tokenizer: FakeTokenizer,
        *,
        eos_token_id: int | Sequence[int] | None = 2,
        pad_token_id: int | None = 0,
    ) -> None:
        self.tokenizer = tokenizer
        self.generation_config = SimpleNamespace(
            eos_token_id=eos_token_id, pad_token_id=pad_token_id
        )
        self.device = "cuda:0"
        self.hf_device_map = {"": 0}
        self.generated_ids: list[int] = [2]
        self.raise_error: BaseException | None = None
        self.generate_calls: list[dict[str, Any]] = []
        self.eval_called = False

    def eval(self) -> "FakeModel":
        self.eval_called = True
        return self

    def generate(
        self,
        *,
        input_ids: FakeTensor,
        attention_mask: FakeTensor,
        **kwargs: Any,
    ) -> FakeTensor:
        self.generate_calls.append(
            {
                "input_ids": input_ids.tolist(),
                "attention_mask": attention_mask.tolist(),
                "kwargs": dict(kwargs),
            }
        )
        if self.raise_error is not None:
            raise self.raise_error
        max_new_tokens = int(kwargs["max_new_tokens"])
        generated = [int(token) for token in self.generated_ids[:max_new_tokens]]
        rows = input_ids.tolist()
        return FakeTensor([list(row) + generated for row in rows])


class FakeCuda:
    def __init__(self, *, available: bool = True, device_count: int = 1) -> None:
        self.available = available
        self.device_count_value = device_count
        self.seed_calls: list[int] = []
        self.reset_calls = 0
        self.allocated = {"0": 1_000_000_000}
        self.reserved = {"0": 2_000_000_000}

    def is_available(self) -> bool:
        return self.available

    def device_count(self) -> int:
        return self.device_count_value

    def manual_seed_all(self, seed: int) -> None:
        self.seed_calls.append(int(seed))

    def memory_allocated(self, index: int = 0) -> int:
        return self.allocated.get(str(index), 0)

    def memory_reserved(self, index: int = 0) -> int:
        return self.reserved.get(str(index), 0)

    def max_memory_allocated(self, index: int = 0) -> int:
        return self.allocated.get(str(index), 0) * 2

    def max_memory_reserved(self, index: int = 0) -> int:
        return self.reserved.get(str(index), 0) * 2

    def reset_peak_memory_stats(self) -> None:
        self.reset_calls += 1


class FakeTorch:
    float16 = "torch.float16"
    bfloat16 = "torch.bfloat16"
    float32 = "torch.float32"
    __version__ = "2.9.1"

    def __init__(self, *, cuda: FakeCuda | None = None) -> None:
        self.cuda = cuda or FakeCuda()
        self.version = SimpleNamespace(cuda="12.6", cudnn="9.10")
        self.seed_calls: list[int] = []
        self.inference_mode_calls = 0

    def manual_seed(self, seed: int) -> None:
        self.seed_calls.append(int(seed))

    def inference_mode(self) -> Any:
        self.inference_mode_calls += 1
        return nullcontext()


def _runtime_config(
    spec: Any,
    tokenizer: FakeTokenizer,
    *,
    device_map: Mapping[str, Any] | None = None,
    gpu_names: Sequence[str] = ("Tesla T4",),
    gpu_count: int = 1,
    load_seconds: float = 12.5,
    dependency_versions: Mapping[str, str | None] | None = None,
    load_peak_memory: Mapping[str, Any] | None = None,
    compute_dtype: str | None = None,
    quantization: str | None = None,
    attn_implementation: str | None = None,
) -> ModelRuntimeConfig:
    template_hash = sha256_text(tokenizer.chat_template)
    selected_compute = compute_dtype or spec.compute_dtype
    selected_quant = quantization or spec.quantization
    selected_attn = attn_implementation or spec.attn_implementation
    generation_extra = {
        "enable_thinking": spec.enable_thinking,
        "chat_template_sha256": template_hash,
        "chat_template_style": spec.chat_template_style,
        "quantization": selected_quant,
        "compute_dtype": selected_compute,
        "attn_implementation": selected_attn,
    }
    return ModelRuntimeConfig(
        model_id=spec.model_id,
        model_revision=spec.revision,
        tokenizer_revision=spec.tokenizer_revision,
        chat_template_sha256=template_hash,
        chat_template_style=spec.chat_template_style,
        enable_thinking=spec.enable_thinking,
        quantization=selected_quant,
        compute_dtype=selected_compute,
        attn_implementation=selected_attn,
        generation_extra=generation_extra,
        device_map=dict(device_map if device_map is not None else {"": 0}),
        gpu_names=tuple(gpu_names),
        gpu_count=gpu_count,
        load_seconds=load_seconds,
        dependency_versions=dict(
            dependency_versions
            if dependency_versions is not None
            else {"torch": "2.9.1", "transformers": "4.57.6"}
        ),
        load_peak_memory=dict(load_peak_memory or {}),
    )


def _make_backend(
    model_key: str = "qwen3-14b",
    *,
    tokenizer: FakeTokenizer | None = None,
    model: FakeModel | None = None,
    torch_module: FakeTorch | None = None,
    runtime_overrides: Mapping[str, Any] | None = None,
    backend_spec: Any | None = None,
) -> tuple[HuggingFaceBackend, FakeTokenizer, FakeModel, FakeTorch, ModelRuntimeConfig]:
    spec = backend_spec or get_model_spec(model_key)
    tokenizer = tokenizer or FakeTokenizer(spec)
    model = model or FakeModel(tokenizer)
    torch_module = torch_module or FakeTorch()
    runtime = _runtime_config(spec, tokenizer, **dict(runtime_overrides or {}))
    backend = HuggingFaceBackend(
        spec=spec,
        model=model,
        tokenizer=tokenizer,
        runtime_config=runtime,
        torch_module=torch_module,
    )
    return backend, tokenizer, model, torch_module, runtime


def _request(
    backend: HuggingFaceBackend,
    *,
    model: ModelIdentity | None = None,
    generation: GenerationConfig | None = None,
    system: str = "Fixed system instruction.",
    user: str = "Score this synthetic essay.",
) -> BackendRequest:
    spec = backend.spec
    return BackendRequest(
        messages=(
            BackendMessage(role="system", content=system),
            BackendMessage(role="user", content=user),
        ),
        model=model or ModelIdentity(spec.model_id, spec.revision),
        generation=generation
        or backend.generation_config(max_new_tokens=8, seed=42),
    )


def test_model_registry_contains_four_pinned_models_with_specific_policies() -> None:
    assert MODEL_ORDER == (
        "qwen3-14b",
        "qwen3-8b",
        "gemma-3-12b-it",
        "qwen3-30b-a3b-instruct-2507",
    )
    assert len(model_specs_public()) == 4
    assert get_model_spec("Qwen/Qwen3-14B").key == "qwen3-14b"
    assert get_model_spec("qwen3-14b-instruct").key == "qwen3-14b"
    primary = MODEL_SPECS["qwen3-14b"]
    assert primary.role == "primary"
    assert primary.revision == "40c069824f4251a91eefaf281ebe4c544efd3e18"
    assert primary.quantization == "nf4"
    assert primary.compute_dtype == "float16"
    assert primary.enable_thinking is False
    assert primary.chat_template_kwargs["enable_thinking"] is False
    gemma = MODEL_SPECS["gemma-3-12b-it"]
    assert gemma.gated is True
    assert gemma.license == "gemma"
    assert gemma.fp16_compatible is False
    assert gemma.compute_dtype == "float32"
    assert gemma.enable_thinking is None
    moe = MODEL_SPECS["qwen3-30b-a3b-instruct-2507"]
    assert moe.min_gpus == 2
    assert moe.default_execution_mode == "shard"
    assert moe.enable_thinking is None
    assert "enable_thinking" not in moe.chat_template_kwargs
    for key in MODEL_ORDER:
        spec = MODEL_SPECS[key]
        assert len(spec.revision) == 40 and len(spec.tokenizer_revision) == 40
    with pytest.raises(KeyError):
        get_model_spec("unknown/model")
    with pytest.raises(ValueError):
        get_model_spec("   ")
    with pytest.raises(ValueError):
        replace(primary, revision="main")


def test_effective_runtime_identity_excludes_environment_and_load_measurements() -> None:
    spec = MODEL_SPECS["qwen3-14b"]
    tokenizer = FakeTokenizer(spec)
    first = _runtime_config(
        spec,
        tokenizer,
        device_map={"": 0},
        gpu_names=("Tesla T4",),
        gpu_count=1,
        load_seconds=10.0,
        dependency_versions={"torch": "2.9.1", "transformers": "4.57.6"},
    )
    second = _runtime_config(
        spec,
        tokenizer,
        device_map={"model.layers.0": 0, "model.layers.1": 1},
        gpu_names=("Tesla T4", "Tesla T4"),
        gpu_count=2,
        load_seconds=95.0,
        dependency_versions={"torch": "2.9.1", "transformers": "4.57.6"},
    )
    assert first.configuration_sha256() == second.configuration_sha256()
    changed = _runtime_config(spec, tokenizer, compute_dtype="float32")
    assert changed.configuration_sha256() != first.configuration_sha256()
    assert first.identity_payload()["generation_extra"] == {
        "enable_thinking": False,
        "chat_template_sha256": sha256_text(tokenizer.chat_template),
        "chat_template_style": spec.chat_template_style,
        "quantization": spec.quantization,
        "compute_dtype": spec.compute_dtype,
        "attn_implementation": spec.attn_implementation,
    }
    assert "device_map" not in first.identity_payload()
    assert "load_seconds" not in first.identity_payload()


@pytest.mark.parametrize(
    ("model_key", "expected_kwargs"),
    [
        ("qwen3-14b", {"enable_thinking": False}),
        ("qwen3-8b", {"enable_thinking": False}),
        ("gemma-3-12b-it", {}),
        ("qwen3-30b-a3b-instruct-2507", {}),
    ],
)
def test_chat_template_rendering_uses_native_model_specific_kwargs(
    model_key: str, expected_kwargs: dict[str, Any]
) -> None:
    backend, tokenizer, model, _, _ = _make_backend(model_key)
    request = _request(backend, system="UNCHANGED SYSTEM TEXT", user="UNCHANGED USER TEXT")
    rendered = render_chat_prompt(
        request.messages,
        tokenizer,
        chat_template_kwargs=backend.spec.chat_template_kwargs,
    )
    assert "UNCHANGED SYSTEM TEXT" in rendered
    assert "UNCHANGED USER TEXT" in rendered
    call = tokenizer.template_calls[-1]
    assert call["kwargs"] == expected_kwargs
    assert call["tokenize"] is False
    assert call["add_generation_prompt"] is True
    response = backend.generate(request)
    assert response.status is ExecutionStatus.SUCCESS
    assert model.generate_calls[-1]["kwargs"]["do_sample"] is False
    assert model.generate_calls[-1]["kwargs"]["repetition_penalty"] == 1.0


def test_missing_system_or_user_message_and_template_errors_are_sanitized() -> None:
    spec = get_model_spec("qwen3-14b")
    for tokenizer_kwargs, expected_code in (
        ({"preserve_system": False}, HF_SYSTEM_INSTRUCTION_DROPPED),
        ({"preserve_user": False}, HF_USER_MESSAGE_DROPPED),
        ({"template_error": True}, HF_TEMPLATE_ERROR),
    ):
        tokenizer = FakeTokenizer(spec, **tokenizer_kwargs)
        backend, _, model, _, _ = _make_backend(
            "qwen3-14b", tokenizer=tokenizer
        )
        response = backend.generate(_request(backend))
        assert response.status is ExecutionStatus.PERMANENT_FAILURE
        assert response.failure is not None
        assert response.failure.kind is FailureKind.PERMANENT
        assert response.failure.code == expected_code
        assert "SECRET" not in response.failure.message
        assert "SECRET" not in response.failure.to_dict()["message"]
        assert "raw template failure" not in str(response.metadata)
        if expected_code == HF_TEMPLATE_ERROR:
            assert response.metadata["exception_type"] == "ValueError"
        else:
            assert dict(response.metadata) == {}
        assert model.generate_calls == []


def test_single_request_extracts_only_generated_tokens_and_records_usage() -> None:
    backend, tokenizer, model, torch_module, _ = _make_backend("qwen3-14b")
    response_text = '{"criteria": "synthetic"}'
    model.generated_ids = tokenizer.ids_for_text(response_text) + [2]
    request = _request(backend, system="SYSTEM_SENTINEL", user="USER_SENTINEL")
    response = backend.generate(request)
    assert response.status is ExecutionStatus.SUCCESS
    assert response.raw_text == response_text
    assert "SYSTEM_SENTINEL" not in response.raw_text
    assert "USER_SENTINEL" not in response.raw_text
    assert response.input_tokens == len(
        _short_prompt_tokens(tokenizer, request, backend)
    )
    assert response.output_tokens == len(model.generated_ids)
    assert response.finish_reason == "stop"
    assert response.latency_seconds is not None and response.latency_seconds >= 0
    assert response.metadata["eos_reached"] is True
    assert response.metadata["truncated"] is False
    call = model.generate_calls[-1]
    assert call["kwargs"]["do_sample"] is False
    assert call["kwargs"]["repetition_penalty"] == 1.0
    assert call["kwargs"]["max_new_tokens"] == 8
    assert call["kwargs"]["pad_token_id"] == 0
    assert call["kwargs"]["eos_token_id"] == 2
    assert torch_module.seed_calls == [42]
    assert torch_module.cuda.seed_calls == [42]
    assert torch_module.inference_mode_calls == 1


def _short_prompt_tokens(
    tokenizer: FakeTokenizer, request: BackendRequest, backend: HuggingFaceBackend
) -> list[int]:
    rendered = render_chat_prompt(
        request.messages,
        tokenizer,
        chat_template_kwargs=backend.spec.chat_template_kwargs,
    )
    return tokenizer.ids_for_text(rendered)


def test_eos_stop_success_and_cap_truncation_are_distinct() -> None:
    # EOS reached below the cap => success.
    backend, tokenizer, model, _, _ = _make_backend("qwen3-8b")
    response_words = ["hello", "world"]
    model.generated_ids = tokenizer.ids_for_text(" ".join(response_words)) + [2]
    request = _request(backend, generation=backend.generation_config(max_new_tokens=8, seed=42))
    response = backend.generate(request)
    assert response.status is ExecutionStatus.SUCCESS
    assert response.raw_text == "hello world"
    assert response.finish_reason == "stop"
    assert response.output_tokens == 3  # includes terminating EOS token
    assert response.metadata["eos_reached"] is True
    assert response.metadata["truncated"] is False

    # Cap reached without EOS => truncation response (never success).
    backend2, tokenizer2, model2, _, _ = _make_backend("qwen3-8b")
    model2.generated_ids = tokenizer2.ids_for_text("one two three four")[:3]
    request2 = _request(
        backend2,
        generation=backend2.generation_config(max_new_tokens=3, seed=42),
    )
    response2 = backend2.generate(request2)
    assert response2.status is ExecutionStatus.TRUNCATION
    assert response2.finish_reason == "length"
    assert response2.failure is not None
    assert response2.failure.kind is FailureKind.TRUNCATION
    assert response2.failure.code == "output_truncated"
    assert response2.output_tokens == 3
    assert response2.metadata["truncated"] is True
    assert response2.metadata["eos_reached"] is False


def test_batch_left_padding_attention_masks_and_usage_counts() -> None:
    backend, tokenizer, model, _, _ = _make_backend("qwen3-14b")
    response_text = "synthetic batch output"
    model.generated_ids = tokenizer.ids_for_text(response_text) + [2]
    short = _request(
        backend,
        system="Short system.",
        user="Tiny user.",
        generation=backend.generation_config(max_new_tokens=16, seed=42),
    )
    long = _request(
        backend,
        system="A much longer system instruction with many more words.",
        user="A longer user message that forces left padding in the batch.",
        generation=backend.generation_config(max_new_tokens=16, seed=42),
    )
    responses = backend.generate_batch([short, long])
    assert len(responses) == 2
    for response in responses:
        assert response.status is ExecutionStatus.SUCCESS
        assert response.raw_text == response_text
        assert response.output_tokens == len(model.generated_ids)
        assert response.metadata["eos_reached"] is True
    assert any(
        response.metadata["padded_input_tokens"] > response.metadata["input_tokens"]
        for response in responses
    )
    assert responses[1].metadata["padded_input_tokens"] == responses[1].metadata["input_tokens"]
    call = model.generate_calls[-1]
    assert len(call["input_ids"]) == 2
    first_mask = call["attention_mask"][0]
    assert first_mask[0] == 0 and first_mask[-1] == 1
    padded_length = len(call["input_ids"][0])
    assert all(len(row) == padded_length for row in call["input_ids"])
    assert responses[0].input_tokens == sum(first_mask)
    assert responses[1].input_tokens == sum(call["attention_mask"][1])
    assert responses[0].input_tokens < responses[1].input_tokens
    encode_call = tokenizer.encode_calls[-1]
    assert encode_call["padding"] is True
    assert encode_call["truncation"] is False
    assert tokenizer.padding_side == "left"


def test_batch_and_single_configuration_model_and_context_guards() -> None:
    backend, _, model, _, runtime = _make_backend("qwen3-14b")
    wrong_model = ModelIdentity("different/model", "0" * 40)
    mismatch = backend.generate(_request(backend, model=wrong_model))
    assert mismatch.status is ExecutionStatus.PERMANENT_FAILURE
    assert mismatch.failure is not None and mismatch.failure.code == HF_MODEL_MISMATCH

    wrong_extra = backend.generate(
        _request(
            backend,
            generation=backend.generation_config(
                max_new_tokens=8, seed=42
            ).__class__(
                do_sample=False,
                seed=42,
                max_new_tokens=8,
                repetition_penalty=1.0,
                extra={"chat_template_style": "tampered"},
            ),
        )
    )
    assert wrong_extra.status is ExecutionStatus.PERMANENT_FAILURE
    assert wrong_extra.failure is not None
    assert wrong_extra.failure.code == HF_CONFIGURATION_MISMATCH

    sampling = backend.generate(
        _request(
            backend,
            generation=GenerationConfig(
                do_sample=True,
                seed=42,
                max_new_tokens=8,
                temperature=0.7,
                extra=dict(runtime.generation_extra),
            ),
        )
    )
    assert sampling.status is ExecutionStatus.PERMANENT_FAILURE
    assert sampling.failure is not None
    assert sampling.failure.code == HF_CONFIGURATION_MISMATCH

    first = _request(backend, generation=backend.generation_config(max_new_tokens=8, seed=42))
    second = _request(backend, generation=backend.generation_config(max_new_tokens=9, seed=42))
    batched = backend.generate_batch([first, second])
    assert len(batched) == 2
    for response in batched:
        assert response.status is ExecutionStatus.PERMANENT_FAILURE
        assert response.failure is not None
        assert response.failure.code == HF_BATCH_CONFIGURATION_MISMATCH
    # Mixed validation failure in a batch fails the whole batch closed.
    mixed = backend.generate_batch([first, _request(backend, model=wrong_model)])
    assert all(
        response.failure is not None
        and response.failure.code == HF_BATCH_REQUEST_MISMATCH
        for response in mixed
    )
    assert model.generate_calls == []

    # Context-length guard uses the attention-mask input length + max_new_tokens.
    spec = get_model_spec("qwen3-14b")
    tiny_spec = replace(spec, max_context_tokens=5)
    tiny_backend, _, tiny_model, _, _ = _make_backend(
        "qwen3-14b", backend_spec=tiny_spec
    )
    too_long = tiny_backend.generate(
        _request(
            tiny_backend,
            generation=tiny_backend.generation_config(max_new_tokens=4, seed=42),
        )
    )
    assert too_long.status is ExecutionStatus.PERMANENT_FAILURE
    assert too_long.failure is not None
    assert too_long.failure.code == HF_CONTEXT_LENGTH_EXCEEDED
    assert tiny_model.generate_calls == []


def test_tokenizer_and_decode_failures_use_fixed_sanitized_codes() -> None:
    spec = get_model_spec("qwen3-14b")
    bad_tokenizer = FakeTokenizer(spec, encode_error=True)
    backend, _, model, _, _ = _make_backend("qwen3-14b", tokenizer=bad_tokenizer)
    response = backend.generate(_request(backend))
    assert response.status is ExecutionStatus.PERMANENT_FAILURE
    assert response.failure is not None
    assert response.failure.code == HF_TOKENIZER_ERROR
    assert "SECRET" not in str(response.metadata)
    assert model.generate_calls == []

    decode_tokenizer = FakeTokenizer(spec, decode_error=True)
    backend2, _, model2, _, _ = _make_backend(
        "qwen3-14b", tokenizer=decode_tokenizer
    )
    model2.generated_ids = [2]
    response2 = backend2.generate(_request(backend2))
    assert response2.status is ExecutionStatus.PERMANENT_FAILURE
    assert response2.failure is not None
    assert response2.failure.code == HF_DECODE_ERROR
    assert "SECRET" not in str(response2.metadata)

    with pytest.raises(ValueError):
        backend.generate_batch([])


def test_resource_failures_are_classified_with_sanitized_fixed_messages() -> None:
    class OutOfMemoryError(Exception):
        pass

    backend, _, model, _, _ = _make_backend("qwen3-14b")
    model.raise_error = OutOfMemoryError(
        "CUDA out of memory trying to allocate SECRET_ESSAY_FRAGMENT"
    )
    response = backend.generate(_request(backend))
    assert response.status is ExecutionStatus.RESOURCE_FAILURE
    assert response.failure is not None
    assert response.failure.kind is FailureKind.RESOURCE
    assert response.failure.code == HF_CUDA_OOM
    assert response.failure.message == "CUDA out of memory"
    assert "SECRET_ESSAY_FRAGMENT" not in response.failure.message
    assert "SECRET_ESSAY_FRAGMENT" not in str(response.metadata)
    assert response.metadata["exception_type"] == "OutOfMemoryError"

    backend2, _, model2, _, _ = _make_backend("qwen3-14b")
    model2.raise_error = RuntimeError("CUDA error: illegal memory access SECRET")
    response2 = backend2.generate(_request(backend2))
    assert response2.status is ExecutionStatus.RESOURCE_FAILURE
    assert response2.failure is not None
    assert response2.failure.kind is FailureKind.RESOURCE
    assert response2.failure.code == HF_CUDA_ERROR
    assert "SECRET" not in response2.failure.message
    assert "SECRET" not in str(response2.metadata)

    backend3, _, model3, _, _ = _make_backend("qwen3-14b")
    model3.raise_error = ValueError("bad input SECRET details")
    response3 = backend3.generate(_request(backend3))
    assert response3.status is ExecutionStatus.PERMANENT_FAILURE
    assert response3.failure is not None
    assert response3.failure.kind is FailureKind.PERMANENT
    assert response3.failure.code == HF_PERMANENT_ERROR
    assert "SECRET" not in response3.failure.message
    assert "SECRET" not in str(response3.metadata)


def test_fixed_rubric_condition_integrity_and_identical_generation_identity() -> None:
    context = build_synthetic_context(workload_tokens=(256,))
    assert verify_synthetic_prompt_integrity(context, target_tokens=256)[
        "same_essay_across_conditions"
    ]
    built_prompts = {
        condition: build_prompt(
            essay_text=context.workload(256).essay_text,
            writing_prompt=context.workload(256).writing_prompt,
            condition=condition,
            rubric_payload=context.payloads[condition],
        )
        for condition in ("full", "names", "shuffled")
    }
    verify_prompt_condition_parity(built_prompts)
    assert {built.system_message.content for built in built_prompts.values()} == {
        SYSTEM_INSTRUCTION
    }
    backend, tokenizer, model, _, _ = _make_backend("qwen3-14b")
    generation = backend.generation_config(max_new_tokens=8, seed=42)
    # 2 tokens + EOS so every condition succeeds.
    model.generated_ids = tokenizer.ids_for_text("ok response") + [2]
    responses = []
    for condition, built in built_prompts.items():
        request = BackendRequest(
            messages=messages_from_dicts(built.messages),
            model=ModelIdentity(backend.spec.model_id, backend.spec.revision),
            generation=generation,
        )
        responses.append(backend.generate(request))
        rendered_call = tokenizer.template_calls[-1]
        assert rendered_call["messages"][0]["content"] == built.system_message.content
        assert rendered_call["messages"][1]["content"] == built.user_message.content
        assert rendered_call["kwargs"] == {"enable_thinking": False}
    assert all(
        response.status is ExecutionStatus.SUCCESS for response in responses
    )
    assert len({generation.configuration_sha256() for _ in responses}) == 1
    generation_kwargs = [call["kwargs"] for call in model.generate_calls]
    assert len(generation_kwargs) == 3
    assert all(
        kwargs["do_sample"] is False
        and kwargs["max_new_tokens"] == 8
        and kwargs["repetition_penalty"] == 1.0
        for kwargs in generation_kwargs
    )


def test_loader_validation_guards_without_model_download(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import aes.backends.huggingface as hf_module

    spec = get_model_spec("qwen3-14b")
    with pytest.raises(HuggingFaceLoadError) as no_gpus:
        load_huggingface_backend(spec, gpu_ids=(), execution_mode="replica")
    assert no_gpus.value.code == "invalid_gpu_selection"

    with pytest.raises(HuggingFaceLoadError) as replica_two:
        load_huggingface_backend(spec, gpu_ids=(0, 1), execution_mode="replica")
    assert replica_two.value.code == "invalid_gpu_selection"

    with pytest.raises(HuggingFaceLoadError) as shard_one:
        load_huggingface_backend(spec, gpu_ids=(0,), execution_mode="shard")
    assert shard_one.value.code == "insufficient_gpus"

    def missing_torch(name: str, *_: Any, **__: Any) -> Any:
        if name == "torch":
            raise ImportError("not installed")
        return object()

    monkeypatch.setattr(hf_module.importlib, "import_module", missing_torch)
    with pytest.raises(HuggingFaceLoadError) as torch_missing:
        load_huggingface_backend(spec, gpu_ids=(0,), execution_mode="replica")
    assert torch_missing.value.code == "torch_unavailable"

    fake_torch = FakeTorch(cuda=FakeCuda(available=False))
    fake_transformers = SimpleNamespace()
    monkeypatch.setattr(
        hf_module.importlib,
        "import_module",
        lambda name, *_: fake_torch
        if name == "torch"
        else fake_transformers
        if name == "transformers"
        else object(),
    )
    with pytest.raises(HuggingFaceLoadError) as no_cuda:
        load_huggingface_backend(spec, gpu_ids=(0,), execution_mode="replica")
    assert no_cuda.value.code == "cuda_unavailable"

    fake_torch_with_cuda = FakeTorch()
    monkeypatch.setattr(
        hf_module.importlib,
        "import_module",
        lambda name, *_: fake_torch_with_cuda
        if name == "torch"
        else fake_transformers
        if name == "transformers"
        else object(),
    )
    gemma = get_model_spec("gemma-3-12b-it")
    with pytest.raises(HuggingFaceLoadError) as fp16_gemma:
        load_huggingface_backend(
            gemma,
            gpu_ids=(0,),
            execution_mode="replica",
            compute_dtype="float16",
        )
    assert fp16_gemma.value.code == "fp16_incompatible"

    class NoBf16Cuda(FakeCuda):
        def is_bf16_supported(self) -> bool:
            return False

    fake_torch_no_bf16 = FakeTorch(cuda=NoBf16Cuda())
    monkeypatch.setattr(
        hf_module.importlib,
        "import_module",
        lambda name, *_: fake_torch_no_bf16
        if name == "torch"
        else fake_transformers
        if name == "transformers"
        else object(),
    )
    with pytest.raises(HuggingFaceLoadError) as no_bf16:
        load_huggingface_backend(
            spec,
            gpu_ids=(0,),
            execution_mode="replica",
            compute_dtype="bfloat16",
        )
    assert no_bf16.value.code == "bfloat16_unsupported"
    with pytest.raises(TypeError):
        load_huggingface_backend("not-a-spec", gpu_ids=(0,))  # type: ignore[arg-type]


def test_synthetic_guard_rejects_official_rubric_context() -> None:
    from aes.benchmark.plan import assert_synthetic_only

    context = build_synthetic_context(workload_tokens=(256,))
    assert_synthetic_only(context)
    with pytest.raises(SyntheticOnlyViolation):
        assert_synthetic_only(object())  # type: ignore[arg-type]
