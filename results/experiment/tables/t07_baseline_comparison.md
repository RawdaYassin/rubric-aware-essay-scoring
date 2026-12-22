# T07 mean baseline comparison

Mandatory simple baseline: per-criterion arithmetic mean of development labels (development n = 3911). The baseline is constant across essays within a criterion; QWK is approximately zero (chance-level) by construction when gold varies, while MAE can be lower than a systematically under-scoring model because predicted values sit near the dense middle of the label distribution.

## Baseline metrics on the 300 fallback essays

| Scope | n | QWK | QWK 95% CI | MAE | MAE 95% CI |
| --- | --- | --- | --- | --- | --- |
| Macro | 300 | 0.0000 | [0.0000, 0.0000] | 0.4972 | [0.4647, 0.5311] |
| Cohesion | 300 | 0.0000 | [0.0000, 0.0000] | 0.4917 | [0.4433, 0.5417] |
| Syntax | 300 | 0.0000 | [0.0000, 0.0000] | 0.4883 | [0.4400, 0.5383] |
| Vocabulary | 300 | 0.0000 | [0.0000, 0.0000] | 0.4633 | [0.4167, 0.5117] |
| Phraseology | 300 | 0.0000 | [0.0000, 0.0000] | 0.5083 | [0.4600, 0.5567] |
| Grammar | 300 | 0.0000 | [0.0000, 0.0000] | 0.5033 | [0.4550, 0.5533] |
| Conventions | 300 | 0.0000 | [0.0000, 0.0000] | 0.5283 | [0.4817, 0.5767] |

## Paired condition vs baseline differences (descriptive)

| Condition | Δ macro QWK (cond − baseline) | 95% CI | Δ macro MAE (baseline − cond) | 95% CI | Condition lower MAE than baseline? |
| --- | --- | --- | --- | --- | --- |
| full | 0.1819 | [0.1414, 0.2248] | -0.3383 | [-0.3847, -0.2883] | no |
| names | 0.0912 | [0.0646, 0.1200] | -0.5504 | [-0.5999, -0.5000] | no |
| shuffled | 0.2087 | [0.1667, 0.2518] | -0.2981 | [-0.3439, -0.2511] | no |

Positive ΔMAE means the LLM condition has lower MAE than the mean baseline. All three LLM conditions have positive ΔQWK (discrimination above the constant baseline) but negative ΔMAE (higher absolute error than the constant mean baseline), driven by systematic under-scoring and compressed predicted score ranges.

Bootstrap intervals are nominal 95% percentile intervals from 10,000 joint essay-resampling replicates; they are not familywise-adjusted. Confirmatory contrasts use 10,000 paired vector permutations and Holm correction across H1/H2.
