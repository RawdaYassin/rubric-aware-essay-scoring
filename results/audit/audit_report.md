# T01 Dataset Quality and Leakage Audit (Public Aggregate Report)

This report contains aggregate checks only. It contains no essay text, no per-record identifiers, no raw rater flags and no demographic row data.
Automated checks do not resolve privacy, licensing or external processing authorization.

## Integrity anchors

Verified source files:

- `ELLIPSE_Final_github_train.csv` — rows: 3911, SHA-256: `782344e99668a3ff508d7410c0eb6e36da70f3b28f81c96e367f1ca04924b06c`
- `ELLIPSE_Final_github_test.csv` — rows: 2571, SHA-256: `7e990c6392a9df9554d15bdd22f0b568d19095cd6676ad39cb1eaa69c977ed7a`
- `ellipsis_raw_rater_scores_anon_all_essay.csv` — rows: 8890, SHA-256: `6972b8a960fc9f1986046aacef18792438bf90326ec55a89272932453e2f519b`

Dimensions: development 3911 x 26; test 2571 x 26; total essays 6482.

## Missing values (non-zero columns only)

| Column | Development missing | Test missing |
| --- | --- | --- |
| SES | 0 | 1 |

## Duplicates and split overlap

Within-partition duplicate groups:

| Check | Development groups | Test groups |
| --- | --- | --- |
| Duplicate essay identifiers | 0 | 0 |
| Exact duplicate essay texts | 0 | 0 |
| Normalized duplicate essay texts | 0 | 0 |

Cross-partition overlap:

| Check | Shared values | Cross-partition pairs |
| --- | --- | --- |
| Identifiers | 0 | 0 |
| Exact essay text | 0 | 0 |
| Normalized essay text | 0 | 0 |

No near-duplicate candidate was deleted; all candidates would be flagged for review.

## Label ranges and means

| Column | Dev mean | Test mean | Dev range | Test range |
| --- | --- | --- | --- | --- |
| Overall | 3.105 | 3.103 | 1.0-5.0 | 1.0-5.0 |
| Cohesion | 3.127 | 3.124 | 1.0-5.0 | 1.0-5.0 |
| Syntax | 3.028 | 3.030 | 1.0-5.0 | 1.0-5.0 |
| Vocabulary | 3.236 | 3.224 | 1.0-5.0 | 1.5-5.0 |
| Phraseology | 3.117 | 3.122 | 1.0-5.0 | 1.0-5.0 |
| Grammar | 3.033 | 3.024 | 1.0-5.0 | 1.0-5.0 |
| Conventions | 3.081 | 3.077 | 1.0-5.0 | 1.0-5.0 |

All analytic criteria and Overall are on the 9-point half-point grid [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0] in both partitions.

## Writing prompts

| Split | Unique prompts | Min essays/prompt | Max essays/prompt |
| --- | --- | --- | --- |
| development | 44 | 19 | 297 |
| test | 44 | 3 | 192 |

## Essay length (characters, exact original text)

| Split | Mean | Min | Median | P95 | Max |
| --- | --- | --- | --- | --- | --- |
| development | 2334.5 | 82 | 2173 | 4288 | 6044 |
| test | 2296.9 | 155 | 2151 | 4234 | 6024 |

## Cross-partition near-duplicate candidates

- Algorithm: `word_shingle_prefix_filter_jaccard` with parameters `{'token_pattern': "[a-z0-9']+", 'word_ngram_size': 5, 'jaccard_threshold': 0.5, 'hash_algorithm': 'blake2b-64', 'hash_person': 'aes-nd-v1', 'stochastic': False}`.
- Threshold: Jaccard >= 0.5.
- Candidate pairs flagged for review: **0**.
- Development essays involved: 0; test essays involved: 0.
- Pairs screened: 145688; maximum Jaccard among screened candidates: 0.272727.
- Action: `flag_for_review_never_delete`.

## Scorer input boundary

Allowed scorer-facing columns are `text_id_kaggle, prompt, full_text`. Gold labels, holistic score, demographics, lexical features, rater fields and split indicators are excluded from scorer inputs by construction and tested.

## Privacy status

Public outputs are aggregate-only. Detailed candidate pairs and any record-level linkage evidence are written only under Git-ignored private paths. Privacy, licensing and hosted-processing authorization remain unresolved by automated checks alone.
