# 07 — Statistical analysis plan

## Analysis units and population
Essay is the unit of paired comparison/resampling (six scores are correlated). The primary endpoint is run 1 in Qwen/Qwen3-14B. Gold is released final averaged expert labels; fixed nine ordered categories [1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5]. Analysis code receives test labels only after predictions are sealed. No test tuning, model selection, prompt search, or favorable-run selection. Per-criterion estimates report the number of usable essay/criterion pairs and failure count; primary contrast uses the same essays with all six valid scores in both relevant arms. A three-arm complete common set is a sensitivity comparison. Cross-model comparisons use all compared models/conditions on identical common valid essay IDs; report sample loss and potential missing-not-at-random bias. If author groups become defensibly available, use a preregistered grouped resampling design; otherwise acknowledge that essay-level intervals assume independent essays.

## Baselines — fit on development only
Mandatory simple baseline: per-criterion arithmetic mean of development labels. Secondary: per-criterion median, essay-length-only ridge regression, and word 1–2 gram TF-IDF ridge. Fit all regression preprocessing and hyperparameters solely via development folds (fixed seed; specify exact grids, CV and feature settings at freeze). Clip numeric baseline predictions to [1,5], round to nearest half-point using predefined half-up tie rule for evaluation; optionally report continuous MAE separately, not mixed into headline comparisons. LLM outputs must already be valid grid scores. Predict on same held-out IDs. Report macro and per-criterion QWK/MAE, no fabricated confidence/evidence for baselines. The mean baseline has QWK 0 if gold varies and chance denominator is nonzero; if numerator and denominator both zero, QWK is undefined, not 1.

## Metrics
For fixed ordered categories indexed i,j=0,…,8, quadratic weight w(i,j)=(i-j)^2/64. QWK = 1 − weighted observed disagreement / weighted expected disagreement, where expected table is the independence outer product of observed gold and prediction marginals, normalized consistently with observed table. All nine categories retained even if some absent. 1 = perfect agreement when denominator defined, 0 = chance-weighted agreement, negative = worse-than-chance agreement. QWK is not accuracy and is sensitive to marginals.

Per criterion MAE = mean(|prediction − gold|) (range 0–4). Primary macro QWK = sum of the six criterion QWKs / 6; do not pool essays×traits into a single kappa. Macro MAE = arithmetic mean of six criterion MAEs. If a criterion QWK is undefined (zero expected weighted disagreement), macro is undefined, never silently compute on fewer traits. Record denominator-zero replicates and missing estimates. Proposed report rule: if >1% bootstrap/permutation replicates are undefined, mark that inferential result unstable/unavailable; even below threshold report counts and conditional-on-defined estimate. For permutation, use a conservative p-value treating an undefined permuted statistic as at least as extreme, rather than dropping uninformatively. Do not claim a confirmatory test when observed macro is undefined.

Additional diagnostics: signed mean error (prediction minus gold), RMSE, within-half-point agreement, Spearman correlation (undefined if constant), predicted/gold SD ratio (undefined if zero gold SD), score distribution and confusion matrix. Macro/per-criterion measures kept distinct.

## Primary directional contrasts
- Δ1 = macro QWK(F) − macro QWK(N)
- Δ2 = macro QWK(F) − macro QWK(S)
- Positive favors Full. For secondary MAE, Δ = MAE(comparator) − MAE(F), positive favors Full.

Compute each Δ on the corresponding paired complete essay set. Randomization test: independently draw a fair swap indicator per essay; swap the two complete six-criterion prediction vectors for that essay, preserving their internal correlation, keeping gold fixed, and recompute macro QWK difference. 10,000 permutations using a frozen seed (proposed 2026). One-sided Monte Carlo p = (1 + count(permuted Δ ≥ observed Δ))/(B+1). This is a paired test under a sharp exchangeability/no-condition-effect null; not an exact test for every composite null that merely stipulates nonpositive average QWK. Relate conclusions to the assumption and sampling uncertainty. Apply Holm adjustment to the two preregistered p-values (family alpha=.05; unavailable test treated as not rejected, retain family of two). No paired t-test on per-essay QWK (QWK is a dataset-level statistic).

## Confidence intervals and effect sizes
Use 10,000 joint essay-resampling bootstrap replicates with replacement and fixed seed (proposed 2027). Each draw preserves gold, paired predictions, six traits, and models included in that comparison. Report 2.5th and 97.5th percentile intervals for each per-criterion QWK/MAE, macro metrics, and paired differences. Preserve trait correlation and essay pairing, not independent per-cell resampling. Nominal 95% two-sided intervals (not familywise-adjusted; label as such). If deliberate disproportionate stratification is used, specify appropriate stratified/weighted sensitivity method before final freeze. Report ΔQWK in kappa points, ΔMAE in score points, plus first-run effect uncertainty. If useful, compute paired per-essay absolute-error difference mean and bootstrap CI; avoid Cohen's d on non-independent pooled criterion scores.

## Interpretation rules
| Evidence | Statement |
|---|---|
| Δ>0 and Holm-adjusted p<.05 | Support the corresponding directional hypothesis under the test assumptions |
| Δ≥.05 | Estimated effect reaches proposed practical threshold; uncertainty still matters |
| Nominal CI lower bound ≥.05 | Evidence compatible with at least the proposed practical improvement at that CI level |
| Nominal CI upper bound <.05 | Rules out a +.05 benefit at nominal CI level; not blanket equivalence |
| CI entirely below 0 | Direction is contradicted at nominal CI level; report test/CI distinction |
| Otherwise | Hypothesis not established; examine precision, failures and limits |

No positive-result requirement. Report both hypotheses even if one fails. Do not interpret nonsignificance as proof of no effect or lack of rubric utilization.

## Failure handling
Publish counts of scheduled, attempted, first-attempt valid, recovered, and failed essay-condition records, criterion-score validity and evidence compliance. Report paired denominators and reasons. Initial proposed ≥95% complete paired coverage threshold for unqualified primary inference, finalized before test scoring. Below threshold still report conditional complete-case analysis with missingness caveat; provide fixed-denominator MAE sensitivity assigning max error 4 to every absent score (and bound using 0 as optimistic counterpart). This is a performance penalty/sensitivity, not imputation of actual scores. Compare failure proportions by condition, inspect score/length distribution of missing records after sealing predictions. No QWK fabricated for missing scores. Analyze first-attempt vs retry-recovered and three-arm complete sample as sensitivity if material.

## Human inter-rater reference
Use raw rater IDs and scores only after linkage checks in [04](04_Dataset_Audit_and_EDA.md). On validated eligible linked essays, calculate per-criterion human-rater-1 vs human-rater-2 QWK/MAE with same categories and bootstrap. Report raw rating scale vs final averaged labels and eligible sample counts per criterion. Where possible report model vs each individual rater on same validated subset as a contextual like-for-like comparison. Never equate model-vs-average with human-vs-human or declare superhuman ability merely from higher QWK.

Published pre-adjudication Cohen's kappa in Crossley et al. (as extracted from review): Cohesion .562, Syntax .559, Vocabulary .518, Phraseology .561, Grammar .593, Conventions .580. It is not identified as quadratic weighted and uses a different rating stage. Report separately from computed QWK; the authors' reliability statistics are not accuracy. If raw linkage cannot be defended, provide contextual published values and explain why a comparable numeric ceiling is unavailable. Human agreement is a useful reference, not a mathematical upper bound.

## Exploratory comparisons
Report per-criterion and per-model contrasts with nominal paired CIs; common-sample model differences in gains (e.g., ΔQWK14B−ΔQWK8B), paired bootstrap. Model family/architecture effects are confounded, so no causal size claim. If formal exploratory tests are performed, specify family and use Benjamini–Hochberg FDR (q=.05); clearly label separate from two confirmatory contrasts. Repeat run consistency on frozen subset: exact/within-.5 agreement, per-criterion run-to-run MAE/QWK, score SD and schema compliance. Do not merge repeated predictions into confirmatory run 1.

## Report outputs
Primary contrast table (Δ, CI, p, adjusted p, paired n, result), per-model/condition criterion QWK and MAE with CIs/coverage, baseline table, human reliability reference and linkage caveat; paired comparison plot, per-criterion heatmap/confusion matrix, evidence/score-level error summary, and resource/latency table. Report raw counts and estimates, not just significance stars.
