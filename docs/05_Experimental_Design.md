# 05 — Experimental design

## Study structure
A paired, within-model controlled prompt experiment. Each selected essay is independently scored in all three conditions, yielding six analytic ratings in one model call per essay-condition-run. No conversation state is shared. The complete descriptor assignment is the manipulated factor; each other factor is fixed within a model.

| Condition | Contents | Purpose |
|---|---|---|
| Full (F) | All six criterion names with correctly aligned five-level descriptors | Expert rubric intervention |
| Names (N) | Same names and common score/interpolation instructions; no descriptors | Tests added rubric information (also changes prompt length) |
| Shuffled (S) | Same complete descriptor inventory as F, whole five-level blocks misassigned across all six criteria | Negative control for semantic alignment |

Full vs Names changes length and information amount. Full vs Shuffled changes mapping while preserving descriptor inventory and level order; tokenization may still differ slightly by position and embedded wording may reveal mismatches. A single derangement is not a full factorial or general estimate across every wrong rubric. The experiment does not vary model parameters, number of calls or evidence-first reasoning.

## Models and compute
| Role | Exact proposed checkpoint repository | Justification | Proposed resource |
|---|---|---|---|
| Confirmatory | Qwen/Qwen3-14B | Mid-size dense instruction-capable model, primary test on controlled prompts | Kaggle T4×2, subject to fit/timing |
| Exploratory | Qwen/Qwen3-8B | Smaller dense model in same family | Kaggle T4×2 |
| Exploratory | google/gemma-3-12b-it | Different family and instruction tuning | Colab T4 |
| Exploratory | Qwen/Qwen3-30B-A3B-Instruct-2507 | Larger total checkpoint, sparse MoE; not equivalent to dense active parameter count | Kaggle T4×2, sharding if feasible |

Model names are planned repository identifiers from our discussion, not validated downloaded checkpoints. Before freeze record actual immutable model/tokenizer revisions, terms/access, architecture, precision, templates, library versions, measured GPU fit, and exact device map. Proposed 4-bit bitsandbytes NF4, FP16 compute, SDPA where compatible; no claim of compatibility yet. Disable reasoning mode where supported (non-thinking instruction generation); preserve model-native chat templates, recording any model-specific differences. Use identical settings within each model. Use replicas on two T4s if weights/context fit per GPU; shard MoE if required. Do not combine different backends or revisions under one model ID.

Zero-cost constraint: user reports Kaggle T4×2 and TPU v5e-8, Colab T4 (15 GiB device), free-tier allocations that may vary. Approximate Kaggle planning allocation, subject to verification of current hours and dual-GPU charging: 2h setup/benchmark, 9h primary, 5h 8B, 10h MoE, 4h contingency, plus separate Colab Gemma. Local laptop i7-6500U, ~7 GiB RAM, 2 GiB GeForce 940M; local Ollama Qwen2.5:1.5b-instruct for explicitly labeled resilience demo only. TPU reserved rather than assumed compatible. Optional Gemini 3.5 Flash Lite / Gemma 4 31B user-reported display names are not core models. Confirm eligible model IDs, exact API versions, real quotas, privacy/retention and licensing before allowing any hosted essay inference. No paid calls. Do not mix API outputs into primary model results; optional additions require a dated pre-test amendment and separate exploratory reporting.

## Split and paired sample
Keep the official train (3,911) for development, baselines, pilot and simulation. Official test (2,571) is untouched by prompt tuning/inference until the final manifest is frozen. Shared sample means every core model receives **the same essay IDs**, not disjoint or randomly different essays. This supports matched comparisons and reduces confounding from difficulty. Any extra primary-only sample may increase precision but cannot be used in cross-model head-to-head comparisons. Default confirmatory and cross-model sample is the common sample; define any larger primary analysis explicitly before test runs, retaining a separately reported common-sample analysis. Do not silently replace an unavailable model or select extra essays after seeing results.

Sample size is feasibility- and precision-dependent. Candidate sizes: 100, 200, 300, 500, 750, 1,000, up to eligible 2,571; target 500 shared, proposed minimum target 200 (100 only if clearly labeled constrained exploratory or justified by the dev-only simulation and precision plan). 1,000 preferred expansion if feasible. For three conditions and four models, n=500 implies 6,000 first-run essay calls, each generating six ratings; repeat subset adds 1,200 calls for 50 essays × 3 conditions × 4 models × 2 additional runs. These are counts, not runtime guarantees. Report feasible n and projected/observed call coverage, not the nominal 2,571 if only a subset was scored.

### Proposed deterministic sampling rule for final freeze
- Eligible IDs from official test only after privacy/near-duplicate checks, sorted by stable ID.
- Use writing prompt and proficiency stratum (proposed holistic Overall ≤2.5 / 3.0–3.5 / ≥4.0; verify grid). No label-based tailoring of prompts. A sealed sampling process may use labels to form strata but must expose only IDs to model runners.
- Proportionate allocations by stratum using largest remainders and deterministic tie breaks. If sparse cells make allocations unstable, pool proficiency levels within that prompt using a predeclared rule; do not oversample/alter representation based on test model outcomes. Freeze exact boundaries and sparse-cell rule in the amendment.
- Sample without replacement, fixed seed 42, stable sort and specified RNG version. Manifest lists essay ID, split, text hash, order, eligibility and stratum privately. Model runner receives no labels or strata. Repeat subset chosen by the same proportional strategy from common sample, fixed seed; target 50 essays or all if smaller.
- If stratification is disproportionate, explicitly choose a population-weighted sensitivity estimate or restrict inference to the sampled distribution. Report which stratum is underrepresented. Preserve test split holdout throughout.

## Feasibility planning before final freeze
### A. Synthetic timing/format benchmark
Synthetic inputs are invented text, not ELLIPSE or labeled validation essays. Purpose: test generation, JSON parsing, memory, latency, prompt token lengths, batch sizes and output caps without leaking held-out essays or choosing prompts for accuracy. Use several varied text structures and lengths (256–2,048 input essay tokens, output-length workloads roughly 256–768 tokens, including long-context boundary probes); include difficult punctuation and JSON-looking strings. Benchmark candidate batch sizes 1,2,4,8, 2 warmups and 5 timed runs per feasible configuration. Measure model loading, prompt/context length, prefill + generation time, peak VRAM, throughput, valid schema rate, truncation/OOM, retry and checkpoint overhead. Use real scorer templates for schema testing; distinguish synthetic forced-length performance from normal generation. Document T4 dual charging and Colab session limits. No accuracy claims on synthetic text.

### B. Development-only pilot
After initial registration, choose 20–30 development essays spanning length, proficiency and prompts; run the selected models/conditions with common schema, no test access. Goal: confirm round-trip integration, valid outputs, context budget, prompt escaping, timing, reliability of saving/retries. Avoid selecting models/wording based on favorable accuracy. Any fixes affect all arms and are committed with reason. Pilot is not included in test inference.

### C. Development-only simulation and decision
Resample joint six-trait development score vectors and simulate plausible predictions with diverse QWK baselines (~.2,.4,.6,.8), different error/bias/compression scenarios and low/moderate/high dependency between paired outcomes. Evaluate effects at .02,.03,.05,.10,.15 ΔQWK; target 2,000 simulations per selected scenario (justify computational approximations and verify actual achieved simulated QWK rather than assume exact targets). Estimate directional Holm-adjusted power across the two contrasts at alpha .05, target ≥80% (prefer ≥90%) for +.05 in a representative central scenario, assess sensitivity to alternative assumptions and interval precision. Choose and document central scenario, precision target and budget tradeoff **before** the held-out manifest; proposal: median paired ΔQWK interval half-width ≤.05 in central scenario. Simulated power is planning evidence, not proof of achieved power. Record simulation seeds, error generator, grid, results, assumptions and limitations. If no feasible sample meets goals, proceed transparently at attainable size with wider uncertainty or reduce exploratory models first.

### D. Repeated runs
Run 1 greedy is confirmatory. Target two additional identical-config greedy runs on fixed common repeat subset across conditions/models (3 total), distinguishing reproducibility from sampling uncertainty. Record seeds/device/batch; deterministic decoding does not guarantee bitwise reproduction. Evaluate run consistency independently. Optional stochastic runs (temperature .2, top-p 1) only if approved and frozen pre-test as separate exploratory condition; never pool with greedy run 1.

## Execution priority and threats
Protect primary full/names/shuffled coverage, baseline, valid repeat subset and error analysis first; reduce optional models/extra samples/diagnostics before sacrificing primary parity. If a service is unavailable or quota exhausted, checkpoint, log reason, resume same model/config. No silent swaps. Address pretraining exposure (public ELLIPSE/Kaggle), near-duplicates, shared student unknown, prompt length, single derangement, criterion overlap, quantization/model/template variability, selection from resource constraints, human rating uncertainty, output failures, uncalibrated confidence and test corpus representativeness. See [07](07_Statistical_Analysis_Plan.md) for analysis and [11](11_Final_Freeze_Checklist.md) for gates.
