# T01 Exploratory Data Analysis Report (Public Aggregates)

Development data are used for methodological planning. Held-out test tables are descriptive only (data quality, sampling preparation and integrity verification) and were not used to tune models, prompts or thresholds.

- Development essays: 3,911
- Test essays: 2,571
- Score grid: [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]

## Label means and development/test descriptive differences

| Column | Dev mean | Test mean | Test - Dev | Dev SD | Test SD | TVD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Overall | 3.105 | 3.103 | -0.002 | 0.647 | 0.622 | 0.0158 |
| Cohesion | 3.127 | 3.124 | -0.003 | 0.662 | 0.647 | 0.0286 |
| Syntax | 3.028 | 3.030 | +0.002 | 0.644 | 0.635 | 0.0185 |
| Vocabulary | 3.236 | 3.224 | -0.012 | 0.583 | 0.574 | 0.0124 |
| Phraseology | 3.117 | 3.122 | +0.005 | 0.656 | 0.638 | 0.0117 |
| Grammar | 3.033 | 3.024 | -0.009 | 0.700 | 0.673 | 0.0305 |
| Conventions | 3.081 | 3.077 | -0.004 | 0.671 | 0.660 | 0.0272 |

TVD = total variation distance between the two 9-level score distributions (0 = identical, 1 = disjoint support).

## Holistic proficiency levels and preliminary strata

| Stratum | Development n (%) | Test n (%) |
| --- | ---: | ---: |
| low_1.0_2.5 | 1062 (27.15%) | 677 (26.33%) |
| middle_3.0_3.5 | 2170 (55.48%) | 1467 (57.06%) |
| high_4.0_5.0 | 679 (17.36%) | 427 (16.61%) |

## Essay length (characters)

| Split | Mean | SD | Q05 | Median | Q95 | Max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| development | 2334.5 | 1033.3 | 1010 | 2173 | 4288 | 6044 |
| test | 2296.9 | 1028.2 | 970 | 2151 | 4234 | 6024 |

## Writing prompts

- Unique prompts: development 44, test 44, shared 44, development-only 0, test-only 0.
- Full per-prompt frequency tables are in `tables/prompt_frequencies.json`.

## Development human criterion Spearman correlations

| | Cohesion | Syntax | Vocabulary | Phraseology | Grammar | Conventions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cohesion | 1.000 | 0.674 | 0.642 | 0.670 | 0.621 | 0.643 |
| Syntax | 0.674 | 1.000 | 0.650 | 0.706 | 0.690 | 0.675 |
| Vocabulary | 0.642 | 0.650 | 1.000 | 0.716 | 0.634 | 0.639 |
| Phraseology | 0.670 | 0.706 | 0.716 | 1.000 | 0.706 | 0.644 |
| Grammar | 0.621 | 0.690 | 0.634 | 0.706 | 1.000 | 0.649 |
| Conventions | 0.643 | 0.675 | 0.639 | 0.644 | 0.649 | 1.000 |

## Missingness (non-zero entries)

| Split | Column | Missing n | Missing fraction |
| --- | --- | ---: | ---: |
| test | SES | 1 | 0.000389 |

## Figures

- `figures/score_distributions_by_split.png`
- `figures/criterion_correlation_dev_spearman.png`
- `figures/essay_length_distributions.png`
- `figures/prompt_frequencies.png`
- `figures/holistic_proficiency_levels.png`

## Full machine-readable tables

Tables are written under `results/eda/tables/` and combined in `results/eda/eda_summary.json`. No essay text, student identifier or rater flag appears in public outputs.
