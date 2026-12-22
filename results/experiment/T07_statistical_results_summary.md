# T07 final statistical results summary

**Scope:** sealed held-out test split, predesignated 300-essay Kaggle operational fallback (`kaggle_fallback_300`).

**Operational fallback reason:** Colab GPU quota exhaustion and inability to start a second Kaggle GPU session.

**Model/setting:** `Qwen/Qwen3-8B` (revision `b968826d9c46dd6066d109eabc6255188de91218`), prompt `explicit_json_v2`, batch size 1, seed 42, frozen scoring configuration `ac912075f187071799cab35ebf8856ee6ec2b3b0217d1dc2ec3cb390a96f8a59`, sealed 500-essay packet `18cdaf15c8b01592318a200791e77b65f46303af481d706620bf893f6dce510a`. Only Kaggle workers 0 and 1 completed; Colab worker 2 was unavailable for the recorded operational reason. No inference was rerun, no frozen analysis code or methodology was changed, and no score-directed fallback or selection occurred.

This summary reports the unchanged registered analysis (`results/experiment/final_analysis.json`) and links to the hypothesis decision record (`results/experiment/T07_hypothesis_conclusions.md`), human reliability reference (`results/experiment/T07_human_reliability.md`), and extended quantitative error/evidence analysis (`results/experiment/T07_error_analysis.md`, `results/experiment/final_error_analysis.json`). All values are aggregate statistics; no essay text, IDs, record keys, gold vectors, raw responses, quotes or justifications are included.

## 1. Execution, coverage and validity

| Check | Result |
| --- | --- |
| Unique essays | 300 (nested Kaggle subset of the frozen 500-essay packet) |
| Scheduled requests | 1,200 (300 essays × 3 conditions + 50 repeats × 2 extra runs × 3 conditions) |
| Score-eligible responses | 1,192 / 1,200 |
| Complete three-condition essays (run 1) | 296 / 300 (98.67% ≥ 95% coverage gate) |
| Condition coverage (run 1) | full 300/300, names 296/300, shuffled 300/300 |
| Schema-compliant run-1 responses | full 295/300, names 291/296 eligible (291/300 scheduled), shuffled 296/300 |
| All six criteria evidence-exact (run 1) | full 154/300, names 110/296, shuffled 144/300 |
| Regenerations / recovered after regeneration | 8 / 0 |
| Transport retries | 0 |
| Ineligible requests / unique essays | 8 / 4, all Names |

All eight ineligible responses were Names requests: two repeated essays failed in all three runs (six rows) and two non-repeat essays failed in run 1 (two rows). Every ineligible row used the single allowed identical-prompt regeneration, consumed a second attempt and still failed; no eligible request required regeneration. Failure-code event tallies, fixed-denominator MAE bounds and repeat-subset compliance are listed in `results/experiment/tables/t07_execution_summary.md`. Because Names coverage is 98.67% (above the 95% gate), the primary confirmatory analysis uses the paired eligible rows as registered.

## 2. Condition-level performance (run 1)

Nominal 95% percentile bootstrap intervals from 10,000 joint essay-resampling replicates (not familywise adjusted):

| Condition | n | Macro QWK | QWK 95% CI | Macro MAE | MAE 95% CI |
| --- | --- | --- | --- | --- | --- |
| full | 300 | 0.1819 | [0.1414, 0.2248] | 0.8356 | [0.7919, 0.8789] |
| names | 296 | 0.0912 | [0.0646, 0.1200] | 1.0507 | [0.9992, 1.1033] |
| shuffled | 300 | 0.2087 | [0.1667, 0.2518] | 0.7953 | [0.7533, 0.8383] |

Per-criterion QWK/MAE, signed error, RMSE, exact and within-half-point agreement are in `results/experiment/tables/t07_condition_metrics.md`. On the 296-essay complete three-arm subset, macro QWK / MAE are full 0.1810 / 0.8387, names 0.0912 / 1.0507, and shuffled 0.2073 / 0.7965.

Fixed-denominator MAE sensitivity bounds (absent scores assigned 0 or 4, no QWK fabricated): full [0.8356, 0.8356], names [1.0367, 1.0900], shuffled [0.7953, 0.7953].

## 3. Confirmatory hypothesis tests

Two preregistered one-sided paired vector-swap permutation tests (10,000 permutations, seed-frozen) with Holm adjustment across the H1/H2 family; nominal 95% paired bootstrap intervals (10,000 replicates) are reported separately and are not familywise adjusted. ΔMAE = MAE(comparator) − MAE(full), so positive values favor Full.

| Hypothesis | Contrast | Paired n | Δ Macro QWK | 95% CI | Δ Macro MAE | 95% CI | One-sided p | Holm p | Supported |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| H1: descriptor usefulness | full vs names | 296 | +0.0898 | [0.0569, 0.1217] | +0.2120 | [0.1850, 0.2399] | 0.00010 | 0.00020 | yes |
| H2: semantic alignment | full vs shuffled | 300 | −0.0268 | [−0.0492, −0.0048] | −0.0403 | [−0.0600, −0.0203] | 0.99020 | 0.99020 | no |

Coverage gates passed for both contrasts (paired coverage 0.9867 for H1, 1.0000 for H2); no permutation replicate was undefined or unstable.

- **H1 (Full vs Names): supported under the registered decision rule.** The estimated ΔQWK is +0.0898 with nominal 95% CI lower bound 0.0569, which is above zero and above the prespecified +0.05 practical threshold, and the Holm-adjusted p-value is 0.00020 (< .05). The nominal CI supports compatibility with at least the +0.05 practical improvement at that CI level; this is a precision statement, not proof that the true effect exceeds 0.05. All six per-criterion ΔQWK point estimates favor Full (largest Conventions +0.1628, Grammar +0.1168, Syntax +0.1261; smallest Cohesion +0.0016 with CI spanning zero), and every per-criterion ΔMAE favors Full. Per-criterion values are descriptive (`results/experiment/tables/t07_primary_contrasts.md`) and are not separately multiplicities-corrected.
- **H2 (Full vs Shuffled): not supported.** The estimated ΔQWK is −0.0268 with nominal 95% CI [−0.0492, −0.0048], entirely below zero, and Holm p = 0.99020. The point estimate and CI contradict the hypothesized positive direction at the nominal CI level; there is no evidence that the full aligned rubric outperforms the semantically shuffled rubric. This is not an equivalence or "no effect" claim—the test has uncertainty and the observed direction is negative. Per-criterion point estimates are mixed: Full is higher in point estimate on Cohesion (+0.0258, CI [0.0099, 0.0435]) and Vocabulary (+0.0165, CI [−0.0100, 0.0430], spanning zero), and lower on Conventions (−0.1088), Phraseology (−0.0368), Grammar (−0.0339) and Syntax (−0.0235); ΔMAE follows the same pattern (Cohesion +0.0550, Vocabulary +0.0017, Conventions −0.1183, Grammar −0.1017, Phraseology −0.0367, Syntax −0.0417).

## 4. Mean baseline comparison

The mandatory constant mean baseline (development-label per-criterion arithmetic mean, n = 3,911) on the 300 fallback essays has macro QWK ≈ 0.0000 (CI [0.0000, 0.0000]) and macro MAE 0.4972 (CI [0.4647, 0.5311]). All three LLM conditions exceed the constant baseline on macro QWK (ΔQWK full +0.1819, names +0.0912, shuffled +0.2087) but have *higher* macro MAE than the baseline: baseline-minus-condition ΔMAE is full −0.3383 [−0.3847, −0.2883], names −0.5504 [−0.5999, −0.5000], shuffled −0.2981 [−0.3439, −0.2511]. Thus the model's ranking signal is above chance while its absolute score calibration is worse than predicting the constant development mean, driven by systematic under-scoring and compressed predicted ranges. Full details: `results/experiment/tables/t07_baseline_comparison.md`.

## 5. Repeated-run consistency

Fifty repeated essays were scored twice more under identical frozen settings; repeat runs are not merged into the run-1 confirmatory analysis.

- Eligible repeat pairs: full 50, names 48, shuffled 50 (triple-eligible n: 50/48/50). The only repeat-subset attrition is the same two Names essays ineligible in all three runs.
- Run 1 vs run 2 and run 1 vs run 3: macro QWK = 1.0000, macro MAE = 0.0000, exact agreement = 1.0000, within-half-point = 1.0000 for every condition and every criterion; all 50/50 full, 48/48 names and 50/50 shuffled eligible repeat essays have identical six-score vectors across all three runs (max |Δ| = 0).
- Repeat-subset schema/evidence compliance is otherwise stable: full 50/50 eligible and schema-compliant with 23/50 all-six evidence-exact in each run; names 48/50 eligible and 48/48 eligible schema-compliant with 18/48 all-six evidence-exact; shuffled 50/50 eligible, 48/50 schema-compliant and 21/50 all-six evidence-exact in each run.
- Per-criterion repeat metrics are in `results/experiment/tables/t07_repeat_consistency.md` and `results/experiment/figures/t07_repeat_consistency.png`. QWK = 1.0 bootstrap intervals have undefined replicates because a constant prediction/gold vector produces degenerate expected disagreement; this is expected for perfect deterministic repeat identity, not a failure of the primary analysis.

## 6. Human reference reliability (verified linked subset)

On the strict T01 validated-linkage subset, only **n = 9 of 300** fallback essays had linked individual raw-rater scores (14 of the frozen 500-essay packet). Human-human agreement on this same verified subset:

| Scope | n | QWK | QWK 95% CI | MAE | MAE 95% CI |
| --- | --- | --- | --- | --- | --- |
| Macro | 9 | 0.0499 | [−0.1782, 0.2935] | 0.5000 | [0.2963, 0.7407] |

The macro QWK interval is flagged unstable under the preregistered >1% rule: 394/10,000 bootstrap replicates were undefined; Phraseology also exceeded the threshold (266/10,000 undefined). The subset is tiny, very wide uncertainty applies, and restrictive linkage selection (exact raw/final text correspondence, raw-average agreement, no privacy flag) makes it non-representative. Human-human agreement is a contextual reference, not a ceiling or like-for-like model-vs-human comparison. Descriptive model-vs-individual-rater point estimates on the same n = 9 subset and the published Crossley Cohen's kappa contextual values are in `results/experiment/T07_human_reliability.md` and `results/experiment/tables/t07_human_reliability.md`; no human reliability result should be generalized or interpreted as a ceiling.

## 7. Error and evidence analysis (brief)

- **Systematic under-scoring/compression:** mean signed error is negative for every condition × criterion cell, and predicted score SDs are much narrower than gold SDs in every cell. Error grows steeply with gold level: at gold 5.0, signed error is −1.90 full, −2.60 names, −2.05 shuffled; performance is near the floor at high gold levels. Sparse gold 1.0/1.5 cells (4–5 per condition) are unstable.
- **Criterion differences:** error is largest for Cohesion, Vocabulary, Phraseology and (for Names) Grammar/Conventions; Syntax and Conventions have the highest exact/within-half-point agreement for full and shuffled. Full's advantage over Names is largest on Conventions, Syntax, Grammar and Phraseology; Full vs Shuffled reverses on Conventions and Phraseology.
- **Essay-level errors:** essay mean MAE is 0.8356 full, 1.0507 names, 0.7953 shuffled; 50/300 full, 105/296 names and 48/300 shuffled essays have at least one criterion error ≥2.0. Length and type-token-ratio associations with error are weak (Spearman |ρ| ≈ 0.04–0.11, exploratory).
- **Confidence:** observed confidence is compressed high (all ≥0.70; means 0.88/0.83/0.86), so fixed bins [0,.2), [.2,.4) and [.4,.6) are empty. High-confidence (≥0.8) severe errors (|error| ≥2.0) still occur: 79/1,794 cells full, 189/1,639 names, 80/1,761 shuffled; confidence correlates only weakly with |error| (Spearman 0.083, −0.018, 0.181) and exploratory ECE using within-half-point agreement is 0.428/0.522/0.366. Self-reported confidence is not a validated probability.
- **Exact evidence quotes:** run-1 criterion-level evidence-exact rate is 77.94% full, 72.92% names, 76.44% shuffled; all-six-criteria evidence-exact records are 154/300 full, 110/296 names, 144/300 shuffled. Exact-match status is not consistently associated with lower score error (full exact MAE 0.847 vs non-exact 0.796; names 1.027 vs 1.115; shuffled 0.791 vs 0.810). Verbatim exactness is necessary for quote grounding but does not establish relevance or score support.
- **Qualitative manual evidence review is not available:** the Kaggle session expired before the qualitative evidence-review sample could be exported, and the sealed worker bundle contains only scores, validation flags and aggregate failure codes—not raw quotes, justifications or raw responses. No quotes, explanations or manual-review ratings were reconstructed or invented. Aggregates are in `results/experiment/T07_error_analysis.md` and `results/experiment/tables/`.

## 8. Resource/latency and key limitations

Worker recorded-duration lower bounds are 34,781.9 s and 34,267.0 s (max ~579.7 min ≈ 9.7 h; excludes setup/model loading and undercounts interrupted/resumed wall time), yielding ~2.056 score-eligible requests/min as a lower-bound timing estimate for two workers. The 300-essay fallback has reduced precision relative to the frozen 500-essay plan; H1's nominal lower CI bound is just above +0.05 and is fragile to sampling variability. The fallback occurred for an operational reason recorded before score inspection, not based on results. Optional exploratory discrimination diagnostics proposed in docs/08 (EIC, CMD, cross-criterion QWK/CAG, descriptor-following) were not computed in this reduced-scope analysis; trait, gold-level, essay, confidence and quote analyses above are the prioritized challenge-mandated diagnostics. Residual limitations include the tiny human-linked subset, unavailable qualitative review, imperfect quote/auxiliary compliance, strong central compression/under-scoring at high labels, and a single model/sample fallback. These results do not establish classroom deployment readiness.

## 9. Artifacts and reproduction

- Registered analysis: `results/experiment/final_analysis.json` (per-criterion/macro metrics, CIs, permutation/Holm tests, baseline, confusion matrices, gold-level errors, repeat consistency, human reference).
- Hypothesis decision record: `results/experiment/T07_hypothesis_conclusions.md`.
- Human reliability reference: `results/experiment/T07_human_reliability.md`.
- Extended quantitative error/evidence analysis: `results/experiment/final_error_analysis.json`, narrative `results/experiment/T07_error_analysis.md`, 11 tables in `results/experiment/tables/`, 7 figures in `results/experiment/figures/`.
- Execution/consolidation report: `results/experiment/main_execution_report.json`.
- Implementation/reproduction record: `docs/implementation/T07_Final_Statistical_Analysis.md`.
- Verification report (inputs, hashes, reproducibility, tests, privacy scan and commits): `results/experiment/T07_verification_report.md`.
- All private inputs (bundle, predictions, gold, packet, human reference) remain Git-ignored under `results/private/`; only aggregate outputs are committed.
