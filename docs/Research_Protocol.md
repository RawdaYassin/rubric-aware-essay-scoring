# Research protocol — final executed study

**Research question:** Does supplying aligned expert rubric descriptors improve a zero-shot language model's agreement with human analytic essay scores?

**Gap:** Prior work on rubric-aware AES, rubric detail and trait-specific prompting does not settle whether the actual descriptor-to-criterion alignment, rather than simply supplying more scoring text, improves agreement on the six ELLIPSE analytic traits. The bounded literature synthesis is in [01_Literature_Review.md](01_Literature_Review.md).

## Hypotheses and design

- H1: Full has greater macro QWK than Names (descriptor usefulness).
- H2: Full has greater macro QWK than Shuffled (semantic alignment).
- Full supplies 30 level descriptors, Names supplies no descriptors, Shuffled reassigns entire five-level blocks using the fixed derangement in `config/protocol.initial.json`. Score levels stay attached to their descriptor blocks. No holistic score is used.
- Fixed: model/revision, writing prompt, essay, six names and order, scale, shared output contract, greedy decoding and output length, score and evidence checks. One fixed shuffled mapping; Full vs Names also changes prompt length.

## Data and sampling

ELLIPSE contains 6,482 essays: official development 3,911; official test 2,571 (39.66% held out). Six averaged expert traits (Cohesion, Syntax, Vocabulary, Phraseology, Grammar, Conventions) use the 1.0–5.0 half-point grid. The DOCX supplies five integer anchors per analytic trait. No fine-tuning or gold labels in scoring prompts. The development mean is rounded to the permitted grid per trait and used as the constant baseline.

After privacy and overlap exclusions, 2,518 official test essays were eligible; 53 excluded privacy-flagged records, zero near-duplicate candidates. Raw/final text mismatch and raw-average disagreement were not exclusion criteria for the main final-label scoring pool. Human agreement uses the much stricter linkage rule. Sampling was without replacement, stratified by prompt and proficiency, seed 42; the local packet and manifest seal the sample.

## Final settings and chronology

| Stage | Decision / observed result |
|---|---|
| 20 Dec: initial registration | Original `config/protocol.initial.json` and [03_Pre_Registration.md](03_Pre_Registration.md) retained unchanged. |
| 21 Dec: feasibility | Multi-model design reduced to Qwen3-8B because GPU time/quotas constrained larger/multiple models. Synthetic screen: original prompt 0/3 valid; explicit JSON nesting v2 3/3 at gate and 12/12 across measured batch profiles. No held-out labels or accuracy used. |
| Development pilot | 20 development essays × 3 conditions; 60/60 score-eligible; all 20 complete; 59/60 schema compliant; 32/60 all quotes exact. |
| Size planning | Development-only simulation at ΔQWK +0.05 estimated joint rejection 0.70 for n=300, 0.94 for n=500. These are scenario-dependent planning sensitivities, not empirical power. Target n=500; fallback n=300 with reduced precision. |
| Final freeze (21 Dec) | `a7180197b88191e372ab2a9be494ff41985c7c30`; 500 frozen, split across Kaggle workers 0/1 (150 each) and Colab worker 2 (200); 50 repeat essays in Kaggle, 3 total runs. Frozen config in `config/main_evaluation.distributed.json`. |
| Execution / 22 Dec analysis | Colab GPU quota exhausted; no second Kaggle GPU session. Predesignated fallback selected for operational reason before inspecting scores, 300 essays, 1,200 requests. 1,192 eligible, 296 complete across arms. The planned 200 complement was not executed. |
| Post-analysis cleanup | Public repository reduced after results were sealed. No original outputs, initial registration, or statistical rules changed. |

Earlier documentation referenced Qwen3-14B and several secondary models. Those were plans, not completed confirmatory experiments. See the original chronological amendment log in Git history at the final original analysis commit `f0837b8e40eabb06c1e04effe6e966ef068afd98` (`docs/Protocol_Amendments.md`). Historical internal links in the preserved initial registration resolve at that historical revision.

### Model and scoring

Qwen/Qwen3-8B, HF revision `b968826d9c46dd6066d109eabc6255188de91218`. NF4 4-bit double quantization, FP16 compute, SDPA, Qwen native chat template, thinking disabled, greedy decoding, seed 42, max 1,024 new tokens, batch 1, repetition penalty 1.0. Two independent Tesla T4 replicas. Same explicit_json_v2 instructions in all arms. Treat essays and writing prompts as quoted data. Model returns scores, confidence, justification and one/two exact quotes per criterion. One identical-prompt regeneration for eligible parse/schema/score/truncation failure; two bounded transient transport retries in original execution pipeline. Auxiliary errors do not invalidate valid numerical scores. Record missing scores, no repair or imputation. 

### Statistical analysis (registered)

Primary endpoint: macro average of the six criterion QWKs, run 1. Secondary MAE, per-criterion QWK/MAE, signed error, coverage, evidence and repeat agreement. Compare each contrast on its paired eligible essays; coverage threshold 95%. Report common three-arm sensitivity and mean baseline. Use 10,000 paired essay-vector permutation swaps (seed 2026), one-sided tests, Holm correction across the two primary contrasts, alpha 0.05. Effect size is Δ macro QWK, positive favors Full; ΔMAE = comparator minus Full. Bootstrap 10,000 essay resamples (seed 2027), nominal percentile 95% intervals. QWK undefined replicates reported; >1% undefined flagged unstable. Practical planning target +0.05 QWK. H1/H2 supported only when positive Δ, adjusted p<.05 and coverage passes. Null result does not prove equivalence. Negative CI contradicting positive expectation is reported without claiming a preregistered reverse-direction test.

Human-human QWK/MAE calculated only on verified linked raw ratings with exact text correspondence and raw arithmetic mean matching the final labels. Published unweighted Cohen kappa is contextual, not comparable QWK. The n=9 linked reference is not a reliable ceiling.

## Threats to validity and limitations

Potential public-data training contamination, prompt sensitivity, token length confounding, one shuffle mapping, one model/quantization, smaller fallback sample, selected linkage subset, and dependence between criteria. Exact quotes do not prove relevance or score support. The raw quote/justification artifacts could not be exported before Kaggle expired; manual evidence relevance review was not performed, and no examples were fabricated. No model superiority across families or classroom deployment claims. Confidence is self-reported, not calibrated. Future work: preserve evidence outputs, manual review, replicate with several preregistered shuffles and matched-length neutral text, and another model.
