# T07 execution summary
**Scope:** sealed held-out test, predesignated 300-essay Kaggle fallback (`kaggle_fallback_300`).

**Operational fallback reason:** Colab GPU quota exhaustion and inability to start a second Kaggle GPU session.

**Verified totals:** 300 unique essays; 1,200 scheduled requests; 1,192 score-eligible responses; 296/300 complete three-condition essays (98.67% coverage); 50 repeated essays on the Kaggle workers.

## Run-1 condition coverage

| Condition | Scheduled | Eligible | Coverage | Schema compliant | All six criteria evidence-exact | Fixed-denominator MAE bounds |
| --- | --- | --- | --- | --- | --- | --- |
| full | 300 | 300 | 1.0000 | 295 | 154 | [0.8356, 0.8356] |
| names | 300 | 296 | 0.9867 | 291 | 110 | [1.0367, 1.0900] |
| shuffled | 300 | 300 | 1.0000 | 296 | 144 | [0.7953, 0.7953] |

## Resource and reliability counters

| Metric | Value |
| --- | --- |
| Completed workers | Kaggle GPU workers 0 and 1 (planned workers 0/1/2; Colab worker 2 unavailable) |
| Scheduled / eligible / complete | 1,200 / 1,192 / 296 |
| Regenerations | 8 |
| Transport retries | 0 |
| Ineligible requests / unique essays | 8 / 4 |
| Worker recorded-duration lower bounds (s) | 34781.9, 34267.0 |
| Max recorded duration (min, lower bound) | 579.7 |
| Usable requests/min (lower-bound timing) | 2.056 |

Timing values are lower bounds excluding setup/model loading and may undercount partial wall time if a run was resumed.

## Attempt, regeneration and failure outcomes

| Outcome | Requests |
| --- | --- |
| Scheduled requests | 1200 |
| Score-eligible requests | 1192 |
| First-attempt eligible requests | 1192 |
| Regenerated requests | 8 |
| Recovered after regeneration | 0 |
| Failed after regeneration | 8 |
| Transport retries | 0 |
| Ineligible unique essays | 4 |

All 8 ineligible rows are from Names requests (by run: run 1=4, run 2=2, run 3=2). 2 essays failed in all three runs and 2 non-repeat essays failed in run 1 only. 8 requests were regenerated; 0 recovered and 8 still failed after the one allowed identical-prompt regeneration. 0 transport retries occurred.

### Failure-code event tallies

| Failure code | All requests (attempt/criterion events) | Ineligible responses only |
| --- | --- | --- |
| invalid_criterion_keys | 10 | 10 |
| invalid_quotes | 23 | 0 |
| malformed_json | 6 | 6 |
| missing_confidence | 2 | 2 |
| missing_justification | 8 | 8 |
| missing_quotes | 2 | 2 |
| missing_score | 4 | 4 |
| output_truncated | 6 | 6 |
| quote_not_exact | 2233 | 20 |
| truncated_response | 6 | 6 |

Failure-code tallies are attempt/criterion/quote events, not counts of unique requests; one request can carry multiple codes and one criterion can record more than one non-exact quote. `quote_not_exact` occurs mainly as an auxiliary evidence flag on otherwise score-eligible responses (20 of 2233 events are on the eight ineligible Names responses); auxiliary evidence failures do not invalidate scores or trigger regeneration.

Bootstrap intervals are nominal 95% percentile intervals from 10,000 joint essay-resampling replicates; they are not familywise-adjusted. Confirmatory contrasts use 10,000 paired vector permutations and Holm correction across H1/H2.
