# Completed results

These are the unchanged aggregate observations from the sealed 300-essay Kaggle fallback, not simulated or regenerated model scores.

- `final_analysis.json`: registered metrics, CIs, hypothesis decisions, baseline, repeats, human agreement and errors by criterion/gold level.
- `final_error_analysis.json`: extended aggregated error, confidence, evidence and essay-level summaries.
- `main_execution_report.json`: completion, coverage, runtime, failure counts and frozen bindings.
- `provenance.json`: consolidated original public audit, rubric, feasibility, pilot, planning and packet records (with original source hashes).
- `figures/`: seven original plots. Historical per-metric Markdown tables are recoverable from Git or `bash reproduce_all.sh`.

## 1. Performance and hypotheses

| Condition | n | Macro QWK [95% CI] | Macro MAE [95% CI] |
|---|---:|---|---|
| Full | 300 | 0.1819 [0.1414, 0.2248] | 0.8356 [0.7919, 0.8789] |
| Names | 296 | 0.0912 [0.0646, 0.1200] | 1.0507 [0.9992, 1.1033] |
| Shuffled | 300 | 0.2087 [0.1667, 0.2518] | 0.7953 [0.7533, 0.8383] |

| Contrast | Paired n | ΔQWK [95% CI] | Holm p | Decision |
|---|---:|---|---:|---|
| H1 Full − Names | 296 | +0.0898 [0.0569, 0.1217] | 0.00020 | Supported |
| H2 Full − Shuffled | 300 | −0.0268 [−0.0492, −0.0048] | 0.99020 | Not supported |

H1 supports descriptor usefulness in this setting; H2 does not support the benefit of correct semantic alignment. The observed H2 direction is contrary to expectation, not a result of a preregistered reverse-direction test. Confidence intervals are nominal. Mean baseline MAE 0.4972 beats all three conditions; its QWK is zero. Complete three-arm sensitivity (n=296) has the same qualitative ordering.

![Condition metrics](figures/t07_condition_metrics.png)

![Paired effects](figures/t07_primary_contrasts.png)

## 2. Execution and error analysis

- 1,200 scheduled, 1,192 score-eligible; 8 failures (4 distinct essays, all Names); all 8 regenerations failed; no transport retries. First-run coverage 300/300 Full, 296/300 Names, 300/300 Shuffled.
- Under-scoring and compression across all traits; higher human scores are systematically underestimated, especially Names. Absolute error is substantial even where QWK improves.
- Run-1 all-six exact evidence: 154/300 Full, 110/296 Names, 144/300 Shuffled. Individual criterion exact-quote rates 77.94%, 72.92%, 76.44%. Quote occurrence is not proof of relevance or support.
- Model confidence is overoptimistic: mean 0.884 Full, 0.830 Names, 0.863 Shuffled. Severe high-confidence errors (≥2 points) occur in every condition.
- Valid repeated scores are identical across three runs (50 Full, 48 Names, 50 Shuffled). Greedy decoding makes this expected; it is consistency, not correctness.
- Human-human QWK 0.0499 (nominal 95% CI −0.1782 to 0.2935), MAE 0.5000; only 9 strictly linked essays, 394/10,000 undefined macro bootstrap replicates. This is an unstable selected reference, not a ceiling.

![Errors across score levels](figures/t07_error_level_and_magnitude.png)

![Confidence and exact quotes](figures/t07_confidence_and_evidence.png)

The qualitative quote relevance/support review was not possible because the Kaggle session expired before raw outputs were exported. Only exactness flags and aggregate diagnostics survived. No qualitative examples were reconstructed.

## 3. Integrity

The three primary archived JSON files are byte-identical to the prior verified repository files. The unchanged original preregistration and frozen configuration are retained. The original verification report and historical tables are available at the original Git revision (the verification report follows `f0837b8e40eabb06c1e04effe6e966ef068afd98`). The simplified scripts were written **after** the experiment, and their validation is separate from original test/inference validation.
