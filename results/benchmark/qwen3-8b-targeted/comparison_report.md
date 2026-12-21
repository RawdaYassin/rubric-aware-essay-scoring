# Qwen3-8B targeted synthetic feasibility comparison

**Date:** 21 December 2026 (Cairo) · **Scope:** T04R targeted synthetic screen · **Model:** `Qwen/Qwen3-8B`

**Status:** Actual synthetic feasibility measurements recorded; **synthetic-only, no student essays, no held-out execution, no scoring-quality metrics computed (QWK/MAE/accuracy not available).** The original prompt failed structural validation; `explicit_json_v2` passed the score-feasibility screen. A separate authorized development pilot is still required.

## Source artifacts (preserved unchanged)

| Prompt variant | File | SHA-256 | Status |
|---|---|---|---|
| `original` | `targeted_original.json` | `dd6a12129c0ccce59fd09e97164e1fc981a13822c685a5ea471362ef6a484166` | `not_score_feasible` |
| `explicit_json_v2` | `targeted_explicit_json_v2.json` | `054cb528a6e8dddd5f52047a24ce92fca539f1668dbbdf42f3561f729e79c73e` | `score_feasible` |

Both files report `synthetic_only=true`, `student_essays_used=false`, `held_out_execution_authorized=false` and `quality_metrics_computed=false`. Both passed the repository's public-payload privacy guard (no restricted key classes).

## Verified model, revision and runtime identities

| Field | `targeted_original.json` | `targeted_explicit_json_v2.json` | Verification |
|---|---|---|---|
| `model_id` | `Qwen/Qwen3-8B` | `Qwen/Qwen3-8B` | Matches pinned `qwen3-8b` registry spec |
| `revision` | `b968826d9c46dd6066d109eabc6255188de91218` | `b968826d9c46dd6066d109eabc6255188de91218` | Matches registry immutable revision |
| `runtime.model_revision` / `tokenizer_revision` | identical to `revision` | identical to `revision` | Verified |
| Prompt variant | `original` | `explicit_json_v2` | Selected via `AES_PROMPT_VARIANT` |
| System instruction SHA-256 | `eb0f5776671bfdb6ffa83d463519c6034d9181fb843ef783ee590833a62461bc` | same | Matches T02 frozen hash |
| Response specification SHA-256 | `3317d5e3e4d4f2980dfee55cf0f4b4fe951b38b0d58ce9460a0dde29df46b6ff` | same | Matches T02 frozen hash |
| User message template SHA-256 | `cccd60ccf5b109d3d4431f74f5de4d33ec908635865f8ae9a01ea1272a23e791` | `0b2fdccb005713c816ada9d6ca644ceb1ee5fa9497b82f40335f15eb9f0ea19d` | Each matches code under its prompt variant |
| Runtime configuration SHA-256 | `81f27cd0895acb1c43bf1ff7c24edf422a409aa90320dbd17ee74121079b6bf3` | same | Recomputed from runtime identity: match |
| Quantization | `nf4` | `nf4` | Verified in runtime and generation extra |
| Compute dtype / attention | `float16` / `sdpa` | `float16` / `sdpa` | Verified |
| `enable_thinking` | `false` | `false` | Verified |
| GPU observed in report | `Tesla T4` (1 GPU, `device_map {"": 0}`) | `Tesla T4` (1 GPU, `device_map {"": 0}`) | Single-GPU screen |
| Load seconds | 57.69 | 27.50 | Recorded feasibility metadata |

The dependency versions are identical across both files (`torch 2.9.1+cu126`, `transformers 4.57.6`, `bitsandbytes 0.48.2`, `accelerate 1.12.0`, `cuda 12.6`, etc.).

## Results comparison

| Metric | `original` | `explicit_json_v2` |
|---|---|---|
| Overall status | `not_score_feasible` | `score_feasible` |
| Short gate requests | 3 | 3 |
| Short gate score-eligible | 0 / 3 | 3 / 3 |
| Short gate schema-compliant | 0 / 3 | 3 / 3 |
| Short gate exact evidence | 0 / 3 | 3 / 3 |
| Short gate failure counts | `invalid_top_level_keys` × 3, `missing_criteria` × 3 | none |
| Measured profiles | none (short gate stopped the screen) | `batch1_combined`, `batch2` |
| `batch1_combined` eligible / requests | — | 6 / 6 (`all_eligible=true`) |
| `batch1_combined` schema / exact evidence | — | 6 / 6 · 6 / 6 |
| `batch1_combined` seconds / single-GPU rpm | — | 279.016 s / 1.2903 |
| `batch2` eligible / requests | — | 6 / 6 (`all_eligible=true`) |
| `batch2` seconds / single-GPU rpm | — | 328.674 s / 1.0953 |
| Recommended batch size | `null` | `1` |
| Single-GPU usable requests/min (overall) | `null` | 1.2903 (batch 1) |

`batch1_combined` reuses the three `short_gate` measurements and adds three long-workload (1024-token target) batch-1 measurements; it is one 6-request profile, not 12 independent requests. `batch2` per-case `latency_seconds` fields are `null` in the source; only the profile total is reported.

### Condition-level detail for `explicit_json_v2` (`batch1_combined`, batch size 1)

| Target workload tokens | Condition | Input tokens | Output tokens | Latency (s) | Eligible | Schema | Exact evidence | Failure codes |
|---:|---|---:|---:|---:|---|---|---|---|
| 256 | `full` | 1632 | 397 | 40.255 | yes | yes | yes | — |
| 256 | `names` | 903 | 520 | 50.284 | yes | yes | yes | — |
| 256 | `shuffled` | 1632 | 388 | 39.857 | yes | yes | yes | — |
| 1024 | `full` | 2362 | 421 | 51.302 | yes | yes | yes | — |
| 1024 | `names` | 1633 | 443 | 45.895 | yes | yes | yes | — |
| 1024 | `shuffled` | 2362 | 423 | 51.411 | yes | yes | yes | — |

All six `batch1_combined` cases also report `auxiliary_valid=true`. `batch2` also passed all six cases (`eligible`, `schema_compliant`, `evidence_exact`, `auxiliary_valid` all true) across `full`, `names` and `shuffled`.

### Original prompt condition-level failure (`short_gate`, batch size 1)

| Condition | Input tokens | Output tokens | Latency (s) | Eligible | Schema | Failure codes |
|---|---:|---:|---:|---|---|---|
| `full` | 1396 | 619 | 62.027 | no | no | `invalid_top_level_keys`, `missing_criteria` |
| `names` | 667 | 582 | 56.846 | no | no | `invalid_top_level_keys`, `missing_criteria` |
| `shuffled` | 1396 | 610 | 61.072 | no | no | `invalid_top_level_keys`, `missing_criteria` |

All three backend calls returned `backend_status="success"`; failure was structural (top-level keys / missing `criteria`), not transport. Because the short gate was not all-eligible, no long-workload or batch-size profile was measured for the original prompt.

## Experimental decision verification

| Decision | Evidence in the actual results | Status |
|---|---|---|
| Primary model `Qwen/Qwen3-8B` | Model ID, registry revision and tokenizer revision match in both files | Verified |
| Prompt variant `explicit_json_v2` | Original prompt failed short gate; `explicit_json_v2` passed short gate and both measured profiles with matching prompt hashes | Verified from screen |
| Quantization NF4 | `runtime.quantization="nf4"` and generation-extra `quantization="nf4"` in both files | Verified |
| Batch size 1 | `explicit_json_v2` `recommended_batch_size=1`; `batch1_combined` all-eligible and higher measured single-GPU rate than batch 2 (1.2903 vs 1.0953 rpm). Batch 2 also passed all cases but was not selected. | Verified |
| Execution: two independent GPU replicas | T05 code/packet supports `workers=2` with disjoint round-robin schedules; **the feasibility reports themselves were measured on 1× Tesla T4 (`gpu_count=1`) and state dual-GPU rates are not measured**. | Planned for pilot; not measured by screen |
| Conditions `full`, `names`, `shuffled` | All three conditions present in short gate and profiles; all three passed schema/evidence/eligibility under `explicit_json_v2` | Verified |

## Interpretation boundary

This is **synthetic feasibility evidence**: placeholder synthetic workloads and placeholder rubric condition payloads, no student text, no human ratings and no model quality metric. The original prompt failure is a structural output-compliance failure (wrapper/top-level keys), not evidence about essay-scoring accuracy. The corrected prompt's success demonstrates valid response schema and exact essay-quote evidence validation across the three fixed conditions and both measured batch sizes on one T4; it does not demonstrate QWK/MAE performance, improvement over the original prompt's scoring, or two-replica throughput. Development pilot, licensing/privacy/hosted-processing authorization, precision review and final freeze all remain pending.
