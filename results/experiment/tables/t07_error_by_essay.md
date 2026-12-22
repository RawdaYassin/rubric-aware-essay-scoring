# T07 error analysis by essay

All values are aggregates; no essay identifiers, record keys, essay text or per-essay score vectors are published. Essay-level errors are computed across the six criteria for each run-1 eligible essay.

## Essay-level error distributions

| Condition | n essays | Essay mean MAE | Median | 90th pct | Max | Mean of essay max error | Max essay max error | All six scores exact | Essays with max error ≥2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| full | 300 | 0.8356 | 0.7500 | 1.3333 | 1.9167 | 1.3050 | 2.5000 | 1 | 50 |
| names | 296 | 1.0507 | 1.0833 | 1.5833 | 2.5833 | 1.5287 | 3.0000 | 0 | 105 |
| shuffled | 300 | 0.7953 | 0.7500 | 1.3333 | 1.9167 | 1.2900 | 2.5000 | 0 | 48 |

## Essay error by development-derived length quartile bins

Development-derived whitespace-word quartiles: q25 = 294.0, q50 = 402.0, q75 = 526.5.

| Condition | Length bin | n essays | Mean words | MAE |
| --- | --- | --- | --- | --- |
| full | <=q25 | 96 | 230.6 | 0.8038 |
| full | (q25,q50] | 79 | 347.1 | 0.8059 |
| full | (q50,q75] | 63 | 463.2 | 0.8796 |
| full | >q75 | 62 | 691.8 | 0.8777 |
| names | <=q25 | 95 | 231.7 | 1.0211 |
| names | (q25,q50] | 78 | 347.2 | 1.0203 |
| names | (q50,q75] | 63 | 463.2 | 1.0833 |
| names | >q75 | 60 | 675.4 | 1.1028 |
| shuffled | <=q25 | 96 | 230.6 | 0.7769 |
| shuffled | (q25,q50] | 79 | 347.1 | 0.7595 |
| shuffled | (q50,q75] | 63 | 463.2 | 0.8399 |
| shuffled | >q75 | 62 | 691.8 | 0.8239 |

## Essay error by prompt topic (topics with ≥10 fallback essays shown)

| Condition | Prompt topic | n essays | MAE |
| --- | --- | --- | --- |
| full | Other prompts (<10 essays each) | 133 | 0.8634 |
| full | Distance learning | 22 | 0.9015 |
| full | Success and failure | 18 | 0.6806 |
| full | Being busy | 15 | 0.8000 |
| full | Career commitment | 15 | 0.8611 |
| full | Impact of technology | 14 | 0.8631 |
| full | Three-year high school program | 13 | 0.9551 |
| full | Trying something beyond what you have mastered | 13 | 0.6346 |
| full | Individuality | 12 | 0.7917 |
| full | Positive attitudes | 12 | 0.9028 |
| full | First impressions | 11 | 0.7727 |
| full | Four-day work week | 11 | 0.8258 |
| full | Self-reliance | 11 | 0.7424 |
| names | Other prompts (<10 essays each) | 131 | 1.0827 |
| names | Distance learning | 22 | 1.1212 |
| names | Success and failure | 17 | 0.8382 |
| names | Being busy | 15 | 0.9611 |
| names | Career commitment | 15 | 1.0722 |
| names | Impact of technology | 14 | 1.0238 |
| names | Three-year high school program | 13 | 1.1346 |
| names | Trying something beyond what you have mastered | 13 | 0.9423 |
| names | Positive attitudes | 12 | 1.1250 |
| names | First impressions | 11 | 0.8939 |
| names | Four-day work week | 11 | 1.0303 |
| names | Individuality | 11 | 1.1136 |
| names | Self-reliance | 11 | 1.0455 |
| shuffled | Other prompts (<10 essays each) | 133 | 0.8340 |
| shuffled | Distance learning | 22 | 0.9394 |
| shuffled | Success and failure | 18 | 0.6250 |
| shuffled | Being busy | 15 | 0.6944 |
| shuffled | Career commitment | 15 | 0.8000 |
| shuffled | Impact of technology | 14 | 0.6845 |
| shuffled | Three-year high school program | 13 | 0.8846 |
| shuffled | Trying something beyond what you have mastered | 13 | 0.5833 |
| shuffled | Individuality | 12 | 0.8056 |
| shuffled | Positive attitudes | 12 | 0.8472 |
| shuffled | First impressions | 11 | 0.7197 |
| shuffled | Four-day work week | 11 | 0.7955 |
| shuffled | Self-reliance | 11 | 0.7424 |

## Condition score shifts on the 296-essay common complete set

| Contrast | Mean \|shift\| per essay | Median | 90th pct | Max | Identical six-criterion vectors |
| --- | --- | --- | --- | --- | --- |
| full_minus_names | 0.2323 | 0.1667 | 0.5833 | 1.0833 | 61 (0.2061) |
| full_minus_shuffled | 0.1363 | 0.0833 | 0.3333 | 0.7500 | 91 (0.3074) |
| names_minus_shuffled | 0.3111 | 0.2500 | 0.7500 | 0.9167 | 21 (0.0709) |

## Exploratory text-feature associations

Spearman correlations with essay mean absolute error (descriptive only; no confirmatory inference).

| Condition | Length (words) | Type-token ratio |
| --- | --- | --- |
| full | 0.052 | 0.095 |
| names | 0.055 | 0.114 |
| shuffled | 0.039 | 0.091 |

