# T07 primary hypothesis contrasts

H1 and H2 are the two preregistered directional contrasts on run 1; ΔQWK > 0 favors Full. ΔMAE = MAE(comparator) − MAE(Full), so positive ΔMAE favors Full. The two one-sided permutation p-values use 10,000 paired vector-swap replicates and Holm adjustment across the two-hypothesis family. CIs are nominal 95% joint essay-bootstrap percentile intervals (10,000 replicates) and are not familywise-adjusted.

## Macro hypotheses

| Hypothesis | Contrast | Paired n | Δ macro QWK | 95% CI | Δ macro MAE | 95% CI | One-sided p | Holm p | Supported |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| H1_descriptor_usefulness | full_vs_names | 296 | 0.0898 | [0.0569, 0.1217] | 0.2120 | [0.1850, 0.2399] | 0.00010 | 0.00020 | yes |
| H2_semantic_alignment | full_vs_shuffled | 300 | -0.0268 | [-0.0492, -0.0048] | -0.0403 | [-0.0600, -0.0203] | 0.99020 | 0.99020 | no |

## Per-criterion paired contrasts (descriptive)

| Hypothesis | Criterion | Δ QWK | 95% CI | Δ MAE (comparator − full) | 95% CI |
| --- | --- | --- | --- | --- | --- |
| H1 | Cohesion | 0.0016 | [-0.0172, 0.0206] | 0.0490 | [0.0304, 0.0693] |
| H1 | Syntax | 0.1261 | [0.0528, 0.1982] | 0.2804 | [0.2399, 0.3243] |
| H1 | Vocabulary | 0.0433 | [0.0190, 0.0682] | 0.1182 | [0.0912, 0.1453] |
| H1 | Phraseology | 0.0883 | [0.0568, 0.1198] | 0.2297 | [0.1943, 0.2652] |
| H1 | Grammar | 0.1168 | [0.0700, 0.1645] | 0.2584 | [0.2179, 0.2990] |
| H1 | Conventions | 0.1628 | [0.1108, 0.2149] | 0.3361 | [0.2939, 0.3801] |
| H2 | Cohesion | 0.0258 | [0.0099, 0.0435] | 0.0550 | [0.0367, 0.0750] |
| H2 | Syntax | -0.0235 | [-0.0683, 0.0218] | -0.0417 | [-0.0650, -0.0183] |
| H2 | Vocabulary | 0.0165 | [-0.0100, 0.0430] | 0.0017 | [-0.0283, 0.0317] |
| H2 | Phraseology | -0.0368 | [-0.0666, -0.0086] | -0.0367 | [-0.0667, -0.0067] |
| H2 | Grammar | -0.0339 | [-0.0785, 0.0089] | -0.1017 | [-0.1383, -0.0667] |
| H2 | Conventions | -0.1088 | [-0.1527, -0.0653] | -0.1183 | [-0.1567, -0.0817] |

### Hypothesis conclusions

- **H1 (descriptor usefulness; Full vs Names):** Supported under the registered directional permutation test and Holm correction; the nominal 95% CI lies above zero and above the prespecified +0.05 practical threshold. Δ = 0.0898, 95% CI [0.0569, 0.1217], Holm p = 0.00020.
- **H2 (semantic alignment; Full vs Shuffled):** Not supported; the point estimate is negative and the nominal 95% CI lies entirely below zero, contradicting the hypothesized positive direction at the nominal CI level. No evidence that the full rubric outperforms the shuffled rubric. Δ = -0.0268, 95% CI [-0.0492, -0.0048], Holm p = 0.99020.

Bootstrap intervals are nominal 95% percentile intervals from 10,000 joint essay-resampling replicates; they are not familywise-adjusted. Confirmatory contrasts use 10,000 paired vector permutations and Holm correction across H1/H2.
