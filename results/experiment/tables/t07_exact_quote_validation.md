# T07 exact-quote validation analysis

Available statistic: per-criterion exact-quote validation flag (`evidence_exact`) recorded by the scorer for each eligible response; it is true only when the criterion's quotes were present/valid and every quote occurred verbatim in the essay. The exported worker bundle does not contain raw quotes, quote counts or raw responses; although the sealed packet contains essay text locally, raw quote payloads are unavailable, so quote-instance-level denominators cannot be reconstructed and semantic relevance/support were not manually reviewed.

## Run-1 record and criterion-level validation

| Condition | Eligible records | Criterion cells | Exact-valid cells | Criterion exact rate | Records all six exact | All-six rate | Records any exact | Any rate | Records zero exact |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| full | 300 | 1800 | 1403 | 0.7794 | 154 | 0.5133 | 286 | 0.9533 | 14 |
| names | 296 | 1776 | 1295 | 0.7292 | 110 | 0.3716 | 277 | 0.9358 | 19 |
| shuffled | 300 | 1800 | 1376 | 0.7644 | 144 | 0.4800 | 279 | 0.9300 | 21 |

## Criterion-level exact quote rates (run 1)

| Condition | Criterion | Exact-valid cells | Eligible cells | Rate |
| --- | --- | --- | --- | --- |
| full | Cohesion | 251 | 300 | 0.8367 |
| full | Syntax | 245 | 300 | 0.8167 |
| full | Vocabulary | 222 | 300 | 0.7400 |
| full | Phraseology | 219 | 300 | 0.7300 |
| full | Grammar | 235 | 300 | 0.7833 |
| full | Conventions | 231 | 300 | 0.7700 |
| names | Cohesion | 223 | 296 | 0.7534 |
| names | Syntax | 236 | 296 | 0.7973 |
| names | Vocabulary | 189 | 296 | 0.6385 |
| names | Phraseology | 209 | 296 | 0.7061 |
| names | Grammar | 219 | 296 | 0.7399 |
| names | Conventions | 219 | 296 | 0.7399 |
| shuffled | Cohesion | 236 | 300 | 0.7867 |
| shuffled | Syntax | 238 | 300 | 0.7933 |
| shuffled | Vocabulary | 216 | 300 | 0.7200 |
| shuffled | Phraseology | 221 | 300 | 0.7367 |
| shuffled | Grammar | 235 | 300 | 0.7833 |
| shuffled | Conventions | 230 | 300 | 0.7667 |

## Error by exact-quote status (run 1)

| Condition | Evidence status | Cells | MAE | Within 0.5 | Exact score |
| --- | --- | --- | --- | --- | --- |
| full | exact | 1403 | 0.8468 | 0.4490 | 0.1333 |
| full | non_exact | 397 | 0.7960 | 0.4786 | 0.1486 |
| names | exact | 1295 | 1.0266 | 0.3220 | 0.0849 |
| names | non_exact | 481 | 1.1154 | 0.2703 | 0.0936 |
| shuffled | exact | 1376 | 0.7907 | 0.5015 | 0.1642 |
| shuffled | non_exact | 424 | 0.8101 | 0.4858 | 0.1604 |

Exact-match status was not consistently associated with lower score error (Full exact 0.847 vs non-exact 0.796; Names exact 1.027 vs non-exact 1.115; Shuffled exact 0.791 vs non-exact 0.810). Verbatim exactness is necessary for quote grounding but does not guarantee criterion relevance or score support.


## Exact-quote validity by gold score level (run 1, aggregated across criteria)

| Condition | Gold level | Criterion cells | Exact-quote valid rate |
| --- | --- | --- | --- |
| full | 1.0 | 5 | 0.6000 |
| full | 1.5 | 4 | 0.5000 |
| full | 2.0 | 178 | 0.7809 |
| full | 2.5 | 329 | 0.7903 |
| full | 3.0 | 566 | 0.7650 |
| full | 3.5 | 436 | 0.7890 |
| full | 4.0 | 219 | 0.7717 |
| full | 4.5 | 53 | 0.8679 |
| full | 5.0 | 10 | 0.7000 |
| names | 1.0 | 5 | 1.0000 |
| names | 1.5 | 4 | 0.7500 |
| names | 2.0 | 177 | 0.7345 |
| names | 2.5 | 324 | 0.8025 |
| names | 3.0 | 553 | 0.7559 |
| names | 3.5 | 432 | 0.6968 |
| names | 4.0 | 218 | 0.6422 |
| names | 4.5 | 53 | 0.6792 |
| names | 5.0 | 10 | 0.2000 |
| shuffled | 1.0 | 5 | 0.6000 |
| shuffled | 1.5 | 4 | 0.5000 |
| shuffled | 2.0 | 178 | 0.8258 |
| shuffled | 2.5 | 329 | 0.7751 |
| shuffled | 3.0 | 566 | 0.7774 |
| shuffled | 3.5 | 436 | 0.7592 |
| shuffled | 4.0 | 219 | 0.6712 |
| shuffled | 4.5 | 53 | 0.8679 |
| shuffled | 5.0 | 10 | 0.5000 |

## Exact-quote validity and error by confidence bin (run 1, aggregated across criteria)

| Condition | Confidence bin | Criterion cells | Exact-quote valid rate | MAE | Within 0.5 |
| --- | --- | --- | --- | --- | --- |
| full | [0.6,0.8) | 6 | 1.0000 | 1.0000 | 0.5000 |
| full | [0.8,1.0] | 1794 | 0.7787 | 0.8350 | 0.4554 |
| names | [0.6,0.8) | 137 | 0.7299 | 0.9343 | 0.4526 |
| names | [0.8,1.0] | 1639 | 0.7291 | 1.0604 | 0.2959 |
| shuffled | [0.6,0.8) | 39 | 0.8462 | 0.5641 | 0.7179 |
| shuffled | [0.8,1.0] | 1761 | 0.7626 | 0.8004 | 0.4929 |

## Schema, auxiliary and evidence compliance (run 1 eligible records)

| Condition | Eligible records | Schema compliant | Schema rate | Auxiliary valid incl. evidence | Aux rate | Criterion exact-quote rate |
| --- | --- | --- | --- | --- | --- | --- |
| full | 300 | 295 | 0.9833 | 154 | 0.5133 | 0.7794 |
| names | 296 | 291 | 0.9831 | 110 | 0.3716 | 0.7292 |
| shuffled | 300 | 296 | 0.9867 | 144 | 0.4800 | 0.7644 |

## Qualitative evidence review status

**Not available.** The Kaggle session expired before the qualitative evidence-review sample could be exported. The transferred bundle contains validation flags and scores, but raw responses, quotes, justifications and private T03 scoring stores were not exported; the sealed packet's essay text alone cannot reconstruct the scored evidence sample because the generated quotes and justifications are unavailable. No manual relevance/support ratings, quotes or explanations were produced or invented. Exact-match rates are necessary for verbatim grounding but do not establish that a quote supports a score or is criterion-relevant.
