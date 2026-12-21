# T04 — Model Integration and GPU Feasibility Benchmarking

**Status (21 December 2026): implementation and four-model cloud workflows prepared; four-model GPU measurements pending cloud execution. The separate T04R targeted Qwen/Qwen3-8B synthetic screen has actual supplied aggregate results integrated under `results/benchmark/qwen3-8b-targeted/` (see §7).**

T04 integrates real pinned open-weight Hugging Face checkpoints behind the existing T03 `InferenceBackend` / `ScoringOrchestrator` / `ScoringResultStore` pipeline and prepares reproducible Kaggle (2x Tesla T4) and Colab (1x Tesla T4) synthetic-feasibility benchmark workflows.

No model weights were downloaded into the repository or local environment, no local model inference or real student-essay scoring has run, no held-out data was accessed, no held-out sample was selected, and no QWK/MAE/accuracy or other quality metric was computed. The supplied T04R targeted Qwen3-8B JSON files are synthetic-only external screen aggregates integrated separately; they contain no student essays, raw responses or quality metrics. The four-model T04 feasibility report remains explicitly **pending cloud GPU measurement**; no GPU numbers have been fabricated.

The public pending artifact is [results/benchmark/T04_feasibility_pending.md](../../results/benchmark/T04_feasibility_pending.md) (machine-readable copy: [T04_feasibility_pending.json](../../results/benchmark/T04_feasibility_pending.json)). It is replaced for a given run only by privacy-safe exports from `scripts/consolidate_benchmark.py` after actual measured worker runs.

---

## 1. Model choices and verified checkpoint metadata

All four checkpoints were verified through public Hugging Face API metadata on 21 December 2026 (no weights downloaded) and pinned to immutable 40-character commit revisions. Mutable branch names such as `main` are rejected by `ModelSpec`.

| Registry key | Model | Immutable revision (also tokenizer revision) | Role | Architecture | Parameters | Context tokens | License / gating | Planned execution on Tesla T4 |
|---|---|---|---|---|---:|---:|---|---|
| `qwen3-14b` | `Qwen/Qwen3-14B` | `40c069824f4251a91eefaf281ebe4c544efd3e18` | primary confirmatory | `Qwen3ForCausalLM` | 14,768,307,200 | 40,960 | Apache-2.0, ungated | 1 GPU per independent replica worker; 2 replicas on Kaggle, 1 on Colab |
| `qwen3-8b` | `Qwen/Qwen3-8B` | `b968826d9c46dd6066d109eabc6255188de91218` | exploratory | `Qwen3ForCausalLM` | 8,190,735,360 | 40,960 | Apache-2.0, ungated | 1 GPU per independent replica worker |
| `gemma-3-12b-it` | `google/gemma-3-12b-it` | `96b6f1eccf38110c56df3a15bffe176da04bfd80` | exploratory | `Gemma3ForConditionalGeneration` | 12,187,325,040 | 131,072 | Gemma license, **gated** (requires accepted license + `HF_TOKEN`) | 1 GPU per replica worker; loaded text-only via `AutoModelForCausalLM` |
| `qwen3-30b-a3b-instruct-2507` | `Qwen/Qwen3-30B-A3B-Instruct-2507` | `0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe` | exploratory | `Qwen3MoeForCausalLM` | 30,532,122,624 | 262,144 | Apache-2.0, ungated | **2 GPUs required**, one coordinated sharded worker (`device_map=auto`); Kaggle only |

Registry source: `src/aes/backends/hf_models.py`; verification CLI: `scripts/check_model_checkpoints.py` (local policy check and optional `--check-remote-metadata` API check only; never downloads weights).

### Model-specific template and precision policy

- **Qwen3-14B / Qwen3-8B (hybrid thinking):** use the checkpoint's native chat template with `enable_thinking=False` (non-thinking mode). The structured system instruction and user message from the frozen T02 prompt builder are passed unchanged. Greedy decoding, seed 42, `max_new_tokens=1024`, `repetition_penalty=1.0`, NF4 weights with FP16 compute (`attn_implementation="sdpa"`). Expected to fit one 15 GiB T4; **actual fit and speed must be measured in the cloud**.
- **Qwen3-30B-A3B-Instruct-2507:** its chat template has no `enable_thinking` switch, so no such kwarg is passed. Greedy seed 42 / 1024-token cap, NF4 weights, FP16 compute, `sdpa`, sharded across two GPUs with `device_map="auto"` and a 14 GiB per-GPU load budget. Any CPU/disk offload detected after loading fails closed. Fit on two T4s is a cloud-measurement gate.
- **Gemma-3-12B-IT:** gated; the candidate must accept the Gemma license on Hugging Face and provide `HF_TOKEN` via runtime secret storage. Loaded text-only through `AutoModelForCausalLM` (vision tower omitted). **Compatibility deviation requiring approval before confirmatory use:** NF4 weights with **FP32 compute** instead of FP16 because Gemma 3 is not reliably FP16-stable on pre-Ampere T4 hardware and T4 lacks BF16. This deviation is recorded explicitly in the registry and benchmark runtime identity; it must not be silently changed.
- **Identical scoring instructions across models and conditions:** T02's shared system prompt and three fixed condition payloads (`full`, `names`, `shuffled`) are never modified per model. The adapter verifies that the rendered chat template still contains the full system-instruction string and full user-message content and fails closed (`system_instruction_dropped` / `user_message_dropped`) if a template drops them. Only the model's native template formatting, non-thinking switch where supported, precision and batching differ.

### Effective model runtime identity

`ModelRuntimeConfig` records `model_id`, `model_revision`, `tokenizer_revision`, `chat_template_sha256`, `chat_template_style`, `enable_thinking`, `quantization`, `compute_dtype`, `attn_implementation` and `generation_extra`. The effective generation configuration embeds these values in `GenerationConfig.extra`, so they are bound into deterministic T03 scoring request IDs. Device map, GPU names, loading seconds and dependency versions are recorded separately for feasibility diagnostics and deliberately excluded from the request identity so identical logical requests can be assigned to either independent replica worker. Consolidation rejects workers that disagree on model-level runtime or generation identity.

---

## 2. Architecture

### Reused T03 pipeline (no scoring infrastructure duplicated)

- `src/aes/backends/huggingface.py` — `HuggingFaceBackend(InferenceBackend)` with lazy Torch/Transformers imports. Handles chat-template rendering, no-truncation tokenization, left padding, attention masks, batched greedy generation, EOS-versus-cap extraction, decoding only generated tokens, usage/timing/memory metadata, context-length guard, and fixed sanitized failure codes. Returns `BackendResponse` statuses (`success`, `truncation`, `transient_failure`, `permanent_failure`, `resource_failure`) and never raises on normal backend failures.
- `src/aes/backends/hf_models.py` — immutable model registry/specs, aliases, revision validation and public metadata.
- Existing T03 `ScoringOrchestrator`, `ScoringResultStore`, `ScoringRequest`, `build_scoring_request_identity`, `GenerationConfig`, T02 `build_prompt`, parser/validator and retry/regeneration/checkpoint semantics are used unchanged. The benchmark does **not** parse or persist scores itself.

### Synthetic benchmark pipeline

- `src/aes/benchmark/synthetic.py` — deterministic synthetic essays targeting ~256/512/1024/2048 tokens (words are approximate; actual tokenizer input tokens are measured), one placeholder rubric clearly distinct from the official rubric hash, and a sparse synthetic response fixture with an exact verifiable quote. No official rubric descriptor text or student essays are included. The placeholder rubric uses the fixed protocol shuffle mapping only to generate three structurally valid condition payloads.
- `src/aes/benchmark/plan.py` — deterministic `(target, condition, repeat)` work units, fixed conditions (`full`, `names`, `shuffled`), approved plan limits (`batch_sizes` subset of `1,2,4,8`, repeats 1..5, `max_new_tokens=1024`, seed 42), round-robin disjoint worker partition, held-out execution lock (`held_out_execution_authorized` must remain `false`), synthetic-only guard and quality-metric key guard.
- `src/aes/benchmark/state.py` — atomic integrity-enveloped private worker state (manifest, summary, per-batch `inflight` write-ahead marker, staged responses, per-request progress, completed cell result, archived ambiguous markers).
- `src/aes/benchmark/replay.py` — `ReplayBackend` keyed by canonical hash of structured messages, model identity and effective generation configuration. Replays the measured batch response through the existing orchestrator for the exact same request, and optionally performs bounded live fallback retry/regeneration calls when T03 policy requires them, measuring their extra latency.
- `src/aes/benchmark/runner.py` — one worker execution/resume loop. For each batch cell: writes inflight marker → performs one batch backend call and measures wall time → stages private raw responses atomically → replays each response in request order through `ScoringOrchestrator` using a per-batch `ScoringResultStore` → writes per-request records and sealed cell result → clears markers. Crash after staging resumes by replaying staged responses without repeating the batch call. Unknown inflight completion fails closed unless `--allow-ambiguous-restart` is explicitly supplied, which archives the marker and reruns that cell.
- `src/aes/benchmark/metrics.py` — latency percentiles, memory normalization/merging, availability/compliance/retry/truncation/failure rates, throughput and clearly labelled runtime projections.
- `src/aes/benchmark/aggregation.py` — verifies worker manifests, model/generation/scoring/runtime hashes, synthetic provenance, deterministic disjoint worker partition, exact per-batch-size request coverage, staged/inflight cleanliness, T03 request checkpoints and scoring results, then exports privacy-safe aggregate JSON/Markdown/CSV reports.
- `src/aes/benchmark/environment.py` — privacy-safe environment capture (platform, dependency versions, CUDA device properties, `nvidia-smi`, git metadata, protocol held-out flag; never tokens, usernames or essay text).

### Dual-GPU execution modes and storage rules

- **Replica mode** (Qwen3-14B, Qwen3-8B, Gemma-3-12B-IT on Kaggle 2x T4): `scripts/run_replica_benchmark.py` launches two independent child workers with `CUDA_VISIBLE_DEVICES=0` and `CUDA_VISIBLE_DEVICES=1`. Each loads its own model copy and writes to a disjoint private worker store. Round-robin interleaving assigns each work unit to exactly one worker. Consolidation verifies the partition and coverage.
- **Shard mode** (Qwen3-30B-A3B-Instruct-2507 on Kaggle 2x T4): one coordinated worker sees both GPUs, uses `device_map="auto"` with 14 GiB per-GPU budget, and writes to `worker_0`.
- **Single GPU** (Colab T4): one replica worker on GPU 0 for the three fit-candidate models; Qwen3-30B-A3B is skipped in the Colab notebook because it requires two GPUs.
- Each worker process owns its T03 `ScoringResultStore` exclusively (single-writer). Disjoint stores are checked during consolidation rather than shared across processes.

---

## 3. Synthetic benchmark methodology

- **Synthetic workloads:** four deterministic essays approximately targeting 256, 512, 1024 and 2048 input tokens. The **same** essay text and writing prompt are used across `full`, `names` and `shuffled` conditions; only the synthetic placeholder rubric payload changes by fixed condition. Actual token counts depend on the checkpoint tokenizer and are measured and recorded.
- **Conditions:** exactly the frozen three conditions (`full`, `names`, `shuffled`) with fixed T02 prompt/template and response contract; no model-specific prompt text is added.
- **Batch sizes:** `1, 2, 4, 8` (all requested by default). Each work unit is measured under each batch size; sharing logical request identities across batch sizes is intentional, and consolidation requires each batch-size sweep to cover every planned request identity exactly once across workers. Batch response ordering is bound to exact request keys; any mismatch fails closed.
- **Generation settings:** greedy (`do_sample=false`), seed 42, `repetition_penalty=1.0`, `max_new_tokens=1024`, no truncation of essay/prompt (`tokenizer(..., truncation=False)`), left padding with attention masks for batching, `use_cache=true`. EOS-terminated responses are `success`; hitting the token cap without EOS is a `truncation` response (never a successful score); generation ending early without EOS is `generation_incomplete`. Prompt + max new tokens exceeding model context is rejected (`context_length_exceeded`).
- **Smoke gate:** unless skipped, `run_model_benchmark.py` runs one synthetic request through the real adapter and T03 parser/validator before the benchmark plan. The smoke gate must succeed; it is not a quality metric.
- **Replay and orchestration:** batch calls measure generation; raw responses are private; each response is replayed through T03 `ScoringOrchestrator` for validation, at-most-one identical-prompt regeneration, max-two transient transport retries and checkpointing. Extra live retry/regeneration calls are timed separately and counted.
- **Measured quantities:** model loading seconds, peak CUDA allocator memory (allocated/reserved; load and inference max), initial input/output tokens, batch generation seconds, extra retry/regeneration seconds, validation/persistence (checkpoint) seconds, e2e latency, output tokens/sec and requests/sec, all-score availability, schema compliance, exact quote authenticity, full response compliance, retry/regeneration/truncation/failure rates, cell coverage and checkpoint completeness. Latency is per-request batch-attributed (`batch wall time / batch size`) plus extra call and T03 validation/persistence time; note this is amortized batch latency, not isolated single-request latency, for batch sizes > 1.
- **Availability definitions:**
  - `all_scores_available`: all six numerical criterion scores valid for the request.
  - `schema_compliant`: top-level JSON/schema and per-criterion format valid.
  - `exact_quote_authentic`: all evidence quotes are exact essay substrings.
  - `full_response_compliant`: all scores available + schema valid + auxiliary fields valid + exact quotes authentic (defined separately from score availability, matching T03).
- **No quality metrics:** synthetic essays have no human ratings; QWK/MAE/accuracy and any human-score correlation are not computed, and report guards reject such keys.

### Runtime projections (explicitly `basis=projected`)

From each measured batch-size sweep, the consolidator projects runtimes for **100, 200, 300, 500 and 1000 essays**. Projection assumptions are recorded in the report:

- Base requests = `essays × 3 conditions`.
- Protocol repeat subset: `min(essays, 50)` essays are run `3` total times, so repeated-run requests = `2 × min(N, 50) × 3`.
- Total requests = base + repeated-run requests.
- Model loading time is added once per worker (measured `load_seconds`); replica mode divides per-request time by the number of replica workers, shard mode uses one coordinated worker.
- Measured extra retry/regeneration call count/rate and average extra call duration are extrapolated; measured validation/checkpoint median latency is added per request.
- Loading, generation, retry/regeneration and validation/persistence components are shown separately in seconds/minutes/hours and labelled `basis=projected`.
- Projection excludes human labeling, held-out collection and analysis time. It is an extrapolation from synthetic benchmark behavior, not a measured end-to-end experiment duration.

### Feasibility report columns

`Model | GPU configuration | Peak VRAM | Throughput | Median latency | P90 latency | Score availability | Schema compliance | Projected runtime`

The report also includes projection rows per batch size and separate measured-vs-projected lists. Headline batch size is the measured batch size with highest output-token throughput (ties break to larger batch). Until real cloud runs are consolidated, `results/benchmark/T04_feasibility_pending.*` clearly says `pending_cloud_gpu_benchmark` and marks every measurement cell `pending cloud GPU measurement`.

---

## 4. Cloud GPU environment configuration

Pinned cloud-only inference stack in `requirements-gpu.txt`:

- `torch==2.9.1` installed from `https://download.pytorch.org/whl/cu126`
- `transformers==4.57.6`, `accelerate==1.12.0`, `bitsandbytes==0.48.2`
- `sentencepiece==0.2.1`, `protobuf==6.32.1`, `huggingface-hub==0.36.0`, `safetensors==0.6.2`, `tokenizers==0.22.1`

Cloud requirements:
- Python 3.11 or 3.12 (checked by `scripts/cloud/verify_gpu_environment.py`).
- Tesla T4 runtime with CUDA visible: Kaggle requires 2x T4 for all four models; Colab 1x T4 supports only the three replica candidates.
- Accept Gemma license and expose `HF_TOKEN` as a runtime secret/environment variable (never paste into notebook or commit; token value is never printed).
- `scripts/cloud/install_gpu_stack.sh` refuses to run unless `AES_ALLOW_CLOUD_GPU_INSTALL=cloud-only` is set.
- `scripts/cloud/verify_gpu_environment.py` verifies Python version, pinned package versions/imports, CUDA availability, T4 device names, >=14 GiB per GPU, supported compute capability, bitsandbytes NF4 CUDA quantize/dequantize roundtrip and that protocol `held_out_execution_authorized` is `false`. It writes public-safe JSON and downloads/loads no model weights.
- `scripts/cloud/prefetch_model.py` refuses to run without both the cloud guard and CUDA visibility; it downloads only the pinned checkpoint into the specified cloud cache and prints counts/bytes only. It is run outside benchmark timing; benchmark processes load with `--local-files-only` so loading time reflects local disk-to-GPU loading.
- No local GPU libraries or weights are required/installed by T01–T03 tests. Do not run the install/prefetch scripts locally.

### Disk and gating risks to record during candidate execution

- BF16 source weights are large (for example Qwen3-14B ~29 GB; Qwen3-30B-A3B ~61 GB before on-the-fly NF4 quantization). Free Kaggle/Colab disk sizes vary; a prefetch/load failure due to disk or gating must be recorded as a feasibility failure, not worked around by substituting a different checkpoint or modifying the planned model list.
- The notebooks place the Hugging Face cache in scratch storage where available and clear it after each model is consolidated (`CLEAR_HF_CACHE_AFTER_MODEL=True`) so models do not accumulate in one session. Completed T03 benchmark checkpoints stay under the private runtime root and are unaffected by cache cleanup.
- Gemma-3 requires token/license access; Qwen models are ungated.

---

## 5. Candidate cloud execution instructions

These commands are for the candidate in a **disposable cloud GPU runtime only**. No paid APIs or resources are used, and no student essays/raw rater data/official rubric payloads are uploaded. Keep notebooks and runtime artifacts private; commit only privacy-safe aggregate JSON/Markdown from `results/benchmark/<run_id>/<model_key>/`.

### Option A — Notebooks (recommended)

1. Upload/copy the private repository checkout into the cloud workspace (or clone the private repo there). Do not upload `results/private/` or any dataset/student data.
2. **Kaggle:** create a private notebook with GPU accelerator **GPU T4 x2**, attach the repo in the working workspace (or clone it privately), upload `notebooks/kaggle_model_benchmark.ipynb`, add `HF_TOKEN` as a Kaggle secret (needed for Gemma-3), and run all cells in order.
3. **Colab:** upload `notebooks/colab_model_benchmark.ipynb` to a runtime with **T4 GPU**, add `HF_TOKEN` in Colab secrets if running Gemma-3, ensure the private repo is present in `/content` (or set `AES_REPO_ROOT`), and run all cells in order.
4. The notebook cells perform: repo/runtime detection → cloud-only pinned install → GPU environment verification → registry/remote metadata check → per-model prefetch + smoke gate + benchmark (replica launcher on 2 GPUs; direct replica on 1 GPU; sharded single worker for 30B MoE) → checkpoint/coverage consolidation and public exports → counts-only private checkpoint persistence check → privacy-safe public export zip.
5. Use the same `RUN_ID` to resume after a session restart; completed cells are skipped (re-prefetch may be needed if cache was cleared).
6. Download the public export zip, inspect that it contains only aggregate JSON/Markdown/CSV, and copy only JSON/Markdown public aggregate files into `results/benchmark/<run_id>/<model_key>/` in the private repo if approved for commit. Never copy raw responses or `results/private/`.

### Option B — Equivalent explicit cloud commands

Run inside the cloud runtime from the repository root after uploading the private checkout (none of these run locally):

```bash
# 1. Install pinned GPU stack (cloud only guard required)
AES_ALLOW_CLOUD_GPU_INSTALL=cloud-only bash scripts/cloud/install_gpu_stack.sh

# 2. Verify Tesla T4 environment, packages, NF4 support and held-out-disabled protocol
PYTHONPATH=src python scripts/cloud/verify_gpu_environment.py \
  --expected-gpus 2 --require-t4 --strict-versions \
  --output results/benchmark/cloud_verification.json

# 3. Verify pinned checkpoint revisions/gating without downloading weights
PYTHONPATH=src python scripts/check_model_checkpoints.py --check-remote-metadata

# 4. Optional resume flag: --allow-ambiguous-restart ONLY when intentionally
#    abandoning an uncertain inflight batch marker; default fails closed.
export RUN_ID="kaggle-t04-v1"
```

Per-model commands (cloud cache example `$HF_HOME/hub`; both notebooks manage this automatically):

```bash
# Replica candidate on Kaggle 2x T4 (repeat for qwen3-14b, qwen3-8b, gemma-3-12b-it):
PYTHONPATH=src python scripts/cloud/prefetch_model.py \
  --model qwen3-14b --cache-dir "$HF_HOME/hub"
PYTHONPATH=src python scripts/run_replica_benchmark.py \
  --model qwen3-14b --gpus 0,1 --run-id "$RUN_ID" \
  --batch-sizes 1,2,4,8 --workload-tokens 256,512,1024,2048 \
  --cache-dir "$HF_HOME/hub" --local-files-only
PYTHONPATH=src python scripts/consolidate_benchmark.py \
  --model qwen3-14b --execution-mode replica --run-id "$RUN_ID" \
  --output-dir "results/benchmark/$RUN_ID/qwen3-14b"

# Single-GPU candidate on Colab 1x T4:
PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 python scripts/run_model_benchmark.py \
  --model qwen3-14b --execution-mode replica --worker-index 0 --worker-count 1 \
  --gpu-ids 0 --run-id "$RUN_ID" --batch-sizes 1,2,4,8 \
  --workload-tokens 256,512,1024,2048 --cache-dir "$HF_HOME/hub" \
  --local-files-only

# 30B MoE sharded candidate on Kaggle 2x T4 only:
PYTHONPATH=src python scripts/cloud/prefetch_model.py \
  --model qwen3-30b-a3b-instruct-2507 --cache-dir "$HF_HOME/hub"
PYTHONPATH=src CUDA_VISIBLE_DEVICES=0,1 python scripts/run_model_benchmark.py \
  --model qwen3-30b-a3b-instruct-2507 --execution-mode shard \
  --worker-index 0 --worker-count 1 --gpu-ids 0,1 --max-memory-gib 14.0 \
  --run-id "$RUN_ID" --batch-sizes 1,2,4,8 \
  --workload-tokens 256,512,1024,2048 --cache-dir "$HF_HOME/hub" \
  --local-files-only
PYTHONPATH=src python scripts/consolidate_benchmark.py \
  --model qwen3-30b-a3b-instruct-2507 --execution-mode shard --run-id "$RUN_ID" \
  --output-dir "results/benchmark/$RUN_ID/qwen3-30b-a3b-instruct-2507"
```

- `scripts/run_replica_benchmark.py` launches one child process per physical GPU with disjoint private stores under `results/private/benchmark/<run_id>/<model>/<mode>/worker_<index>/` (root overridable with `--private-root`).
- `consolidate_benchmark.py` verifies all workers/cells/T03 checkpoints; missing or duplicate coverage fails closed. Use `--expected-workers 2` to enforce a specific worker count.
- `consolidate_benchmark.py --pending-template` regenerates the clearly labelled pending report without measurements (already generated in `results/benchmark/T04_feasibility_pending.*`).
- Rerunning a worker with the same `RUN_ID`, model, mode, worker index/count and settings resumes completed cells and staged responses. If a batch call was initiated and the process died before staging responses, the default fails closed with an explicit ambiguous recovery message; only an explicit `--allow-ambiguous-restart` archives the uncertain inflight marker before rerunning that cell.
- Delete/avoid uploading any private benchmark directory from cloud runtime back to local tracked paths. Only privacy-safe aggregates are exported to public paths.

---

## 6. Failure cases and diagnostics

The adapter returns fixed failure codes and fixed messages; raw exception text, essays, prompts, tokens and file paths are never embedded in public failure messages. Exception class names and fixed counts are retained privately/diagnostic metadata.

| Situation | Status | Fixed code |
|---|---|---|
| Chat template cannot render messages / returns empty | `permanent_failure` | `chat_template_error` |
| Template drops system instruction or user message | `permanent_failure` | `system_instruction_dropped` / `user_message_dropped` |
| Tokenizer encode/decode failure | `permanent_failure` | `tokenizer_error` / `decode_error` |
| Request model or revision differs from loaded checkpoint | `permanent_failure` | `model_identity_mismatch` |
| Request generation settings / effective `extra` differ from loaded runtime, or sampling requested | `permanent_failure` | `configuration_mismatch` |
| Batch has mixed model/config identity or generation configurations | `permanent_failure` | `batch_request_mismatch` / `batch_configuration_mismatch` |
| Prompt input tokens + `max_new_tokens` exceeds context | `permanent_failure` | `context_length_exceeded` |
| Model hits cap without EOS | `truncation` | `output_truncated` |
| Generation ends before EOS without reaching cap | `permanent_failure` | `generation_incomplete` |
| CUDA OOM / `OutOfMemoryError` | `resource_failure` | `cuda_out_of_memory` |
| Other CUDA runtime error | `resource_failure` | `cuda_runtime_error` |
| Transport timeout/connection-style exception | `transient_failure` | `transport_error` |
| Other Python/value/generation/shape errors | `permanent_failure` | `permanent_request_error` / `generation_error` / `unexpected_backend_error` |

Model-loading failures (`HuggingFaceLoadError`) use fixed codes such as `torch_unavailable`, `transformers_unavailable`, `cuda_unavailable`, `invalid_gpu_selection`, `insufficient_gpus`, `unsupported_compute_dtype`, `fp16_incompatible`, `bfloat16_unsupported`, `unsupported_quantization`, `chat_template_missing`, `bitsandbytes_unavailable`, `cpu_offload_detected`, `load_out_of_memory`, `gated_access_denied`, `model_load_failed`.

Benchmark-level fail-closed guards:
- Held-out execution authorized or missing/false violation → `HeldOutExecutionLockedError`.
- Non-synthetic context / official rubric / mismatched dataset version → `SyntheticOnlyViolation`.
- Quality metric keys (QWK/MAE/accuracy etc.) in a synthetic report → `SyntheticOnlyViolation`.
- Unknown inflight batch completion → `BenchmarkAmbiguousRecoveryError` until explicit restart flag.
- Backend batch exception or response-count mismatch → `BenchmarkBackendInvocationError` with sanitized code and retained inflight marker.
- Duplicate, missing, malformed or incomplete worker/cell/checkpoint coverage during consolidation → `BenchmarkConsolidationError`.
- Private-output path/symlink or privacy payload violations → `PrivacyViolationError` / fail-closed path checks.
- Context/template/padding/state integrity failures abort or return fixed failure responses rather than silently truncating prompts or reordering responses.

---

## 7. Results and verification status

### T04 four-model GPU feasibility results: pending

- **Measured four-model cloud GPU results:** none yet. T04 GPU feasibility is **not complete** until candidate runs actual cloud measurements on Kaggle/Colab T4 hardware and consolidates real exports. No fabricated numbers are present.
- **Pending report:** `results/benchmark/T04_feasibility_pending.md` and `.json` explicitly report `status=pending_cloud_gpu_benchmark`, all four planned models, and "pending cloud GPU measurement" for every feasibility column. No runtime projections are computed without measured inputs.
- **Colab limitation:** 1x T4 cannot execute Qwen3-30B-A3B-Instruct-2507 (requires 2 GPUs); only Kaggle 2x T4 can measure that model.
- **Gemma deviation:** NF4+FP32 compute is the prepared T4 fallback and requires approval before confirmatory use. If not approved, only the three Qwen checkpoints are confirmatory/exploratory candidates under the original FP16 profile.

### T04R targeted Qwen3-8B synthetic screen: actual supplied results

The single-model T04R targeted screen is separate from the pending four-model T04 report. Its supplied aggregate JSON files and comparison report are preserved under [results/benchmark/qwen3-8b-targeted/](../../results/benchmark/qwen3-8b-targeted/comparison_report.md):

- Model `Qwen/Qwen3-8B`, revision `b968826d9c46dd6066d109eabc6255188de91218`; runtime configuration SHA-256 `81f27cd0895acb1c43bf1ff7c24edf422a409aa90320dbd17ee74121079b6bf3`; NF4 weights, FP16 compute, `sdpa`, `enable_thinking=false`.
- Original prompt: backend calls succeeded, but all three short-gate conditions (`full`, `names`, `shuffled`) failed structural validation (`invalid_top_level_keys`, `missing_criteria`), 0/3 score-eligible; no long-workload or batch profiles were measured.
- `explicit_json_v2`: short gate 3/3 eligible, `batch1_combined` 6/6 and `batch2` 6/6 eligible; schema, exact evidence and auxiliary fields valid in every case. Batch size 1 was recommended (1.2903 versus 1.0953 usable requests/min single GPU for batch 2).
- Measured on 1× Tesla T4 (`gpu_count=1`); **two independent GPU replica throughput was not measured** and remains a development-pilot execution configuration. Synthetic placeholder workloads only; no student essays, held-out execution or scoring-quality metrics.

### Local validation performed (no model weights, no GPU inference)

- `PYTHONPATH=src .venv/bin/pytest -m "not integration" -q` → **221 passed, 8 deselected** on 21 Dec 2026 after T04R/T05 integration (T01–T04 regression plus 4 T05 single-model synthetic tests). The 8 local-corpus integration tests were not rerun in this preparation pass to avoid opening both corpus splits, including held-out text; the prior documented integration result was 8 passed and no test was changed.
- `PYTHONPATH=src .venv/bin/python scripts/check_model_checkpoints.py` (and `--check-remote-metadata`) → passed pinned revision/gating/protocol checks for all four registered models.
- `PYTHONPATH=src .venv/bin/python scripts/consolidate_benchmark.py --pending-template --output-dir results/benchmark` → wrote the clearly labelled pending JSON/Markdown report; public payload/privacy/quality-metric guards passed.
- `scripts/cloud/verify_gpu_environment.py --help` → usage shown, no CPU bypass flag; `install_gpu_stack.sh` without guard → refused with exit 2; `prefetch_model.py` without cloud guard/CUDA → refused with exit 2 and downloaded nothing (also covered by a local guard test).
- Mocked tests cover: native chat-template kwargs per model, system/user preservation and drop rejection, generated-token-only extraction, left padding/attention masks, EOS success vs cap truncation vs incomplete, resource OOM/CUDA classification with sanitized codes, effective runtime/generation identity equality and exclusion of device/load env fields, fixed rubric condition parity/placeholder-only guard, batch validation/ordering, transport retry/regeneration/failure/truncation rates, live fallback latency accounting, crash after staging recovery without repeating batch call, ambiguous inflight fail-closed and explicit restart archive, backend exception marker retention/sanitization, multi-worker replica and shard consolidation, coverage/completeness checks, privacy-safe export and path guards, held-out execution disabled, quality-metric key rejection, runtime projections, pending report safety, notebooks/requirements/script guards.

---

## 8. Limitations and open candidate actions

1. **Actual T4 memory fit is unmeasured**, especially Qwen3-14B NF4/FP16 (expected near/under 15 GiB but allocator overhead is unknown) and Qwen3-30B-A3B NF4/FP16 sharded across 2x15 GiB (activations, KV cache and MoE layers may cause OOM). Only cloud execution can confirm.
2. **Peak VRAM reported is PyTorch CUDA allocator peak tensor memory**, not every CUDA context/driver allocation. Replica worker peaks are local device indices and report per-GPU maximum, with `by_worker` detail; sharded peaks are summed across both GPUs with `by_gpu` detail.
3. **Synthetic workload token targets are approximate** (word-based estimates); measured input tokens depend on each tokenizer and are recorded per request. Synthetic short/long prompts do not include real essay distribution, official rubric text or human ratings, so latency/throughput is a feasibility proxy only.
4. **Throughput/latency with batching is amortized** over measured batch wall time; extra retry/regeneration calls are measured live fallback calls. Projection assumes future runs behave like the measured synthetic run and does not model thermal throttling, shared GPU contention, session time limits or network.
5. **Gemma gating and disk footprint** may require accepting license/token; BF16 downloads before NF4 quantization are large and may exceed free runtime disk. Record failures as feasibility results; do not substitute checkpoints or modify planned settings silently.
6. **No held-out execution**: `held_out_execution_authorized` stays `false`; no final sample selection, no dev-set pilot, no student-essay inference, no quality evaluation, and no hypothesis/preregistration changes are performed by T04. Any later held-out use requires the frozen protocol/freeze gates.
7. **Cloud artifacts privacy:** raw model responses and private benchmark/state directories stay in the disposable cloud runtime and must not be committed or uploaded to public locations. Only privacy-safe aggregate exports belong in `results/benchmark/`; notebook/runtime repository access must remain private.
8. **Candidate next step:** the separate T04R targeted Qwen3-8B synthetic screen is already recorded in `results/benchmark/qwen3-8b-targeted/`; the remaining four-model T04 work is to run the prepared Kaggle (2x T4) and Colab (1x T4) notebooks or explicit cloud commands, download only public aggregate exports, consolidate/record actual measured feasibility, and update the pending four-model feasibility section once available (never fabricate). T05 development pilot preparation is documented separately and requires explicit privacy/licensing/hosted-processing and experiment authorization before packet generation or upload. No paid resources are used.
