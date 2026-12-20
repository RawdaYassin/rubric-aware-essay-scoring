# 03 — Initial preregistration

**Date:** 2026-12-20 (Cairo)  
**Candidate:** Rawda Yassin Ali  
**Status:** Initial registration draft committed locally with the documentation package; not a final held-out protocol or remote submission. No scoring has been undertaken in this documentation task. The candidate should verify/attest the chronology before executing any model experiments.

## Confirmatory commitments
- Research question and directional H1/H2: [02 Research Formulation](02_Research_Formulation.md).
- Within the primary model Qwen/Qwen3-14B, compare Full vs Names and Full vs Shuffled using paired essays and run 1.
- Primary endpoint: macro QWK across six analytic criteria, fixed nine-point ordered grid 1.0–5.0 in 0.5 increments. Secondary: criterion and macro MAE, per-criterion QWK, coverage and failure rates.
- Intervention: descriptor presence and alignment only. Control essay/prompt, criterion names and output order, scale and interpolation, model revision/quantization/template, decoding, schema, query format, token cap, context policy, scoring invocation, and analysis. See [05](05_Experimental_Design.md), [06](06_Scorer_Technical_Specification.md).
- Preserve official ELLIPSE test set (2,571/6,482, 39.66%) as held-out. Do not use test scores for prompt or model selection; sampling service may use target strata only as defined before scoring. All three conditions and models use a common frozen sample. Primary-only expansion, if any, must be decided without test outcomes and labeled.
- Development-only mean baseline required; other baselines secondary. No fine-tuning of LLMs. Model/condition comparison beyond the two primary contrasts is exploratory.
- Directional paired essay-vector permutation test, 10,000 random swaps, Holm adjustment across H1/H2, familywise alpha .05. Paired bootstrap (10,000 joint essay resamples, percentile two-sided 95% intervals). Effect size Δ macro QWK, secondary Δ MAE (comparator minus full, positive = benefit). Details [07](07_Statistical_Analysis_Plan.md).
- Proposed meaningful ΔQWK = +0.05 (study-specific planning threshold, not a universal standard). Report estimates, confidence intervals, adjusted p-values, and coverage. A positive adjusted p<.05 supports the corresponding directional claim; a nonsignificant result is not equivalence. CI wholly below 0 contradicts expected direction; CI upper bound below .05 rules out the proposed meaningful benefit at the nominal CI level. Confidence intervals are nominal unless adjusted explicitly.
- Invalid outputs are preserved and reported; score validity is separate from valid quote/justification; paired complete scores for the relevant contrast, common complete scores for cross-model comparison. Prespecify minimum complete coverage before test scoring; report attrition and failure sensitivity analysis. Never silently delete unsuccessful examples or select only favorable runs.
- Human reference is final averaged expert score; contextual human-human QWK from validated individual rating links where defensible; published Cohen's kappa separately. Human agreement is not a strict mathematical ceiling.
- Freeze random seeds, dataset hashes, permutation, sample/strata, prompt/schema hashes, versions, retry/coverage rules, checkpointing and analysis specification before test scoring.

## Two-stage registration and change policy
1. Review/commit this initial protocol before synthetic timing, development scoring or model experimentation. If any prior model experiment occurred, disclose it instead of backdating.
2. Conduct *only* synthetic runtime/format benchmarks, then a development-only pilot and dev-only precision/power simulations. No evaluation model sees test essays or test labels during feasibility work. Do not choose models or conditions for favorable pilot accuracy.
3. Commit a dated amendment documenting hardware measurements, exact sample size, revisions, final prompts/schema, thresholds and manifests before opening held-out scoring. Preserve this initial commit.
4. Lock test manifest and confirmatory analysis code or specification; do not change the primary hypotheses, test, direction, or endpoint after examining predictions or results. Any later deviations are explicitly exploratory and reported in the final report.

The candidate must complete [11 Final Freeze Checklist](11_Final_Freeze_Checklist.md). Unresolved feasibility does not imply a completed final registration.
