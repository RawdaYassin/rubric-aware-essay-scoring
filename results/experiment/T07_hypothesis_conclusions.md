# T07 hypothesis conclusions

**Scope:** sealed held-out test split, predesignated 300-essay Kaggle operational fallback (`kaggle_fallback_300`). **Operational fallback reason:** Colab GPU quota exhaustion and inability to start a second Kaggle GPU session.

This record states the preregistered H1/H2 decisions from the unchanged registered analysis in `results/experiment/final_analysis.json`. Extended diagnostics elsewhere are descriptive/exploratory and do not change these decisions. All values are aggregate; no essay text, identifiers, record keys, gold vectors or raw responses are included.

## Decision rule

The confirmatory family contains two directional contrasts, each tested with a one-sided paired vector-swap permutation test using 10,000 permutations and Holm adjustment across H1/H2. Nominal 95% paired essay-bootstrap intervals (10,000 joint resampling replicates) are reported alongside but are not familywise-adjusted. A contrast is supported only if the registered directional/Holm rule rejects and the prespecified coverage gate is met; the +0.05 macro-QWK difference is the practical threshold used for interpretation, not a second significance test. ΔQWK > 0 and ΔMAE > 0 favor Full, where ΔMAE = MAE(comparator) − MAE(Full).

## Primary decisions

| Hypothesis | Contrast | Paired n | Coverage | Δ macro QWK | Nominal 95% CI | Δ macro MAE | Nominal 95% CI | One-sided p | Holm p | Decision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| H1: descriptor usefulness | Full vs Names | 296 | 0.9867 | +0.0898 | [0.0569, 0.1217] | +0.2120 | [0.1850, 0.2399] | 0.00010 | 0.00020 | Supported |
| H2: semantic alignment | Full vs Shuffled | 300 | 1.0000 | −0.0268 | [−0.0492, −0.0048] | −0.0403 | [−0.0600, −0.0203] | 0.99020 | 0.99020 | Not supported |

Both coverage gates passed; no permutation replicate was undefined or flagged unstable.

## H1 — descriptor usefulness (Full vs Names): supported

- **Registered decision:** supported (`hypothesis_supported = true`), with Holm p = 0.00020 and a nominal 95% ΔQWK CI wholly above zero.
- **Effect:** Δ macro QWK = +0.0898 and Δ macro MAE = +0.2120 (Full has lower error). The nominal CI lower bound (0.0569) is also above the prespecified +0.05 practical threshold. This is a compatibility/precision statement at the nominal CI level; it is not proof that the true effect exceeds 0.05.
- **Per-criterion pattern (descriptive, not separately multiplicity-corrected):** all six ΔQWK point estimates favor Full. The largest are Conventions +0.1628 [0.1108, 0.2149], Syntax +0.1261 [0.0528, 0.1982] and Grammar +0.1168 [0.0700, 0.1645]; the smallest is Cohesion +0.0016 [−0.0172, 0.0206], whose CI spans zero. Every per-criterion ΔMAE also favors Full (range +0.0490 Cohesion to +0.3361 Conventions). These criterion-level patterns are descriptive and should not be presented as six additional confirmatory tests.
- **Interpretation:** providing the aligned expert descriptors improved macro rank agreement relative to criterion names alone on this fallback sample. The absolute macro QWK remains modest (Full 0.1819), so the result supports a relative descriptor benefit, not strong absolute scoring accuracy.

## H2 — semantic alignment (Full vs Shuffled): not supported

- **Registered decision:** not supported (`hypothesis_supported = false`), with Holm p = 0.99020.
- **Direction:** the observed Δ macro QWK is −0.0268 with nominal 95% CI [−0.0492, −0.0048], entirely below zero; Δ macro MAE is −0.0403 [−0.0600, −0.0203], also favoring Shuffled. The point estimate and nominal CI contradict the hypothesized positive direction.
- **Per-criterion pattern (descriptive):** Full is higher in point estimate on Cohesion (+0.0258 [0.0099, 0.0435]) and Vocabulary (+0.0165 [−0.0100, 0.0430], CI spanning zero), and lower on Conventions (−0.1088 [−0.1527, −0.0653]), Phraseology (−0.0368 [−0.0666, −0.0086]), Grammar (−0.0339 [−0.0785, 0.0089]) and Syntax (−0.0235 [−0.0683, 0.0218]). The Conventions and Phraseology QWK intervals are below zero; the Grammar and Syntax intervals span zero. ΔMAE follows the same direction pattern.
- **Interpretation:** this experiment does not provide evidence that the correctly aligned rubric outperforms the semantically shuffled rubric. It would be incorrect to describe the result as equivalence, "no effect", or evidence that rubric alignment is irrelevant: the test has uncertainty, the observed direction is negative, and the fallback sample is reduced relative to the frozen 500-essay plan. The appropriate conclusion is that the hypothesized positive semantic-alignment advantage was not observed under the registered decision rule.

## Context and boundary conditions

- **Mean baseline:** the constant development-label mean baseline has macro QWK ≈ 0.0000 and macro MAE 0.4972 [0.4647, 0.5311] on the 300 fallback essays. All three LLM conditions exceed the baseline on macro QWK but have higher macro MAE (baseline−condition ΔMAE: Full −0.3383, Names −0.5504, Shuffled −0.2981). The model shows some ranking signal above chance but worse absolute calibration than predicting the constant development mean, consistent with central compression and systematic under-scoring.
- **Repeat consistency:** on eligible repeat pairs, run-1/run-2/run-3 six-score vectors are identical (Full 50/50, Names 48/48, Shuffled 50/50), with run-to-run macro QWK = 1.0 and MAE = 0.0. This demonstrates deterministic repeat behavior under the frozen setup; it does not establish validity or generalize beyond these essays.
- **Fallback and precision:** the analysis uses the predesignated nested 300-essay Kaggle subset because Colab worker 2 was unavailable for the recorded operational reason. The fallback was selected before score inspection, but it has reduced precision/power relative to the frozen 500-essay plan. H1's nominal CI lower bound sits just above +0.05, so the practical-threshold statement is sensitive to sampling variability.
- **Human reference:** the strict linked human subset covers only n = 9 of 300 fallback essays (14/500 frozen; 5 linked rows are in the unexecuted Colab complement). Human-human macro QWK is 0.0499 with an unstable bootstrap interval [−0.1782, 0.2935]; it is a contextual reliability reference, not a ceiling or like-for-like benchmark. See `results/experiment/T07_human_reliability.md`.
- **Qualitative review unavailable:** the planned manual evidence relevance/support review could not be performed because the Kaggle session expired before the qualitative sample could be exported; raw quotes, justifications and private T03 stores were not transferred. No qualitative findings were invented. Exact-quote flags are necessary-but-insufficient grounding checks.
- **No deployment claim:** these results are from one model, one externally executed fallback and a single frozen configuration. They do not establish classroom deployment readiness.

## Artifact pointers

- Registered numeric results: `results/experiment/final_analysis.json`.
- Full statistical summary: `results/experiment/T07_statistical_results_summary.md`.
- Per-criterion contrasts and intervals: `results/experiment/tables/t07_primary_contrasts.md`.
- Quantitative error/evidence analysis: `results/experiment/T07_error_analysis.md` and `results/experiment/final_error_analysis.json`.
- Human reliability: `results/experiment/T07_human_reliability.md`.
- Verification and reproduction: `results/experiment/T07_verification_report.md` and `docs/implementation/T07_Final_Statistical_Analysis.md`.
