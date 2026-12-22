# T07 repeated-run consistency

Fifty repeated essays on the Kaggle workers were run twice more under the same frozen settings; repeated predictions are not merged into the run-1 confirmatory analysis. Among eligible repeat pairs, all score vectors are perfectly identical (per-criterion run-to-run QWK = 1.0, MAE = 0.0, exact agreement = 1.0, within-.5 = 1.0); per-run score SDs are therefore identical among eligible pairs. Repeat-subset attrition: names (2 ineligible in all three runs; 0 run-1 only).

| Condition | Comparison | Pairs | Identical 6-score vectors | Identical rate | Max \|Δ\| | Exact cells | Within 0.5 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| full | run1 vs run2 | 50 | 50 | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| full | run1 vs run3 | 50 | 50 | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| names | run1 vs run2 | 48 | 48 | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| names | run1 vs run3 | 48 | 48 | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| shuffled | run1 vs run2 | 50 | 50 | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| shuffled | run1 vs run3 | 50 | 50 | 1.0000 | 0.0000 | 1.0000 | 1.0000 |

## Repeat-subset eligibility and three-run identity

| Condition | Run1 eligible | Run2 eligible | Run3 eligible | Essays with any ineligible run | Triple-eligible n | All three identical | Identical rate | Max \|Δ\| across runs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| full | 50 | 50 | 50 | 0 | 50 | 50 | 1.0000 | 0.0000 |
| names | 48 | 48 | 48 | 2 | 48 | 48 | 1.0000 | 0.0000 |
| shuffled | 50 | 50 | 50 | 0 | 50 | 50 | 1.0000 | 0.0000 |

## Repeat-subset schema and evidence compliance by run

| Condition | Run | Scheduled | Eligible | Schema compliant | Auxiliary valid | All six criteria evidence-exact |
| --- | --- | --- | --- | --- | --- | --- |
| full | 1 | 50 | 50 | 50 | 23 | 23 |
| full | 2 | 50 | 50 | 50 | 23 | 23 |
| full | 3 | 50 | 50 | 50 | 23 | 23 |
| names | 1 | 50 | 48 | 48 | 18 | 18 |
| names | 2 | 50 | 48 | 48 | 18 | 18 |
| names | 3 | 50 | 48 | 48 | 18 | 18 |
| shuffled | 1 | 50 | 50 | 48 | 21 | 21 |
| shuffled | 2 | 50 | 50 | 48 | 21 | 21 |
| shuffled | 3 | 50 | 50 | 48 | 21 | 21 |

Per-criterion run-to-run metrics and bootstrap intervals are in `final_analysis.json` under `repeat_consistency`; they are all QWK = 1.0 and MAE = 0.0 for every criterion and condition among eligible pairs.
