# T07 error analysis by gold score level

Aggregated across the six criteria for descriptive display; original per-criterion gold-level tables remain in `final_analysis.json` under `error_by_criterion_gold_level` and in the private gold-linked analysis. All nine levels are retained. Levels 1.0 and 1.5 are sparse (4–5 criterion cells per condition) and unstable.

| Condition | Gold level | Criterion cells | MAE | Signed error | Mean predicted | Exact | Within 0.5 | Under-scored rate | Over-scored rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| full | 1.0 | 5 | 0.5000 | 0.5000 | 1.5000 | 0.6000 | 0.6000 | 0.0000 | 0.4000 |
| full | 1.5 | 4 | 0.6250 | 0.6250 | 2.1250 | 0.0000 | 0.7500 | 0.0000 | 1.0000 |
| full | 2.0 | 178 | 0.1713 | 0.1039 | 2.1039 | 0.6742 | 0.9831 | 0.0506 | 0.2753 |
| full | 2.5 | 329 | 0.3526 | -0.3495 | 2.1505 | 0.3070 | 0.9878 | 0.6900 | 0.0030 |
| full | 3.0 | 566 | 0.7553 | -0.7535 | 2.2465 | 0.0265 | 0.4629 | 0.9717 | 0.0018 |
| full | 3.5 | 436 | 1.1261 | -1.1261 | 2.3739 | 0.0115 | 0.0986 | 0.9885 | 0.0000 |
| full | 4.0 | 219 | 1.4886 | -1.4886 | 2.5114 | 0.0091 | 0.0320 | 0.9909 | 0.0000 |
| full | 4.5 | 53 | 1.6792 | -1.6792 | 2.8208 | 0.0000 | 0.0377 | 1.0000 | 0.0000 |
| full | 5.0 | 10 | 1.9000 | -1.9000 | 3.1000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 |
| names | 1.0 | 5 | 0.5000 | 0.5000 | 1.5000 | 0.6000 | 0.6000 | 0.0000 | 0.4000 |
| names | 1.5 | 4 | 0.6250 | 0.3750 | 1.8750 | 0.0000 | 0.7500 | 0.2500 | 0.7500 |
| names | 2.0 | 177 | 0.2514 | -0.1271 | 1.8729 | 0.6102 | 0.8870 | 0.2655 | 0.1243 |
| names | 2.5 | 324 | 0.5401 | -0.5401 | 1.9599 | 0.1327 | 0.8210 | 0.8673 | 0.0000 |
| names | 3.0 | 553 | 0.9268 | -0.9268 | 2.0732 | 0.0018 | 0.2098 | 0.9982 | 0.0000 |
| names | 3.5 | 432 | 1.3750 | -1.3750 | 2.1250 | 0.0000 | 0.0046 | 1.0000 | 0.0000 |
| names | 4.0 | 218 | 1.8188 | -1.8188 | 2.1812 | 0.0000 | 0.0000 | 1.0000 | 0.0000 |
| names | 4.5 | 53 | 2.1226 | -2.1226 | 2.3774 | 0.0000 | 0.0000 | 1.0000 | 0.0000 |
| names | 5.0 | 10 | 2.6000 | -2.6000 | 2.4000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 |
| shuffled | 1.0 | 5 | 0.5000 | 0.5000 | 1.5000 | 0.6000 | 0.6000 | 0.0000 | 0.4000 |
| shuffled | 1.5 | 4 | 0.7500 | 0.7500 | 2.2500 | 0.0000 | 0.7500 | 0.0000 | 1.0000 |
| shuffled | 2.0 | 178 | 0.2107 | 0.1208 | 2.1208 | 0.6236 | 0.9551 | 0.0618 | 0.3146 |
| shuffled | 2.5 | 329 | 0.3587 | -0.3070 | 2.1930 | 0.3040 | 0.9818 | 0.6444 | 0.0517 |
| shuffled | 3.0 | 566 | 0.6935 | -0.6882 | 2.3118 | 0.1254 | 0.4929 | 0.8693 | 0.0053 |
| shuffled | 3.5 | 436 | 1.0631 | -1.0608 | 2.4392 | 0.0138 | 0.2408 | 0.9839 | 0.0023 |
| shuffled | 4.0 | 219 | 1.4018 | -1.4018 | 2.5982 | 0.0137 | 0.0457 | 0.9863 | 0.0000 |
| shuffled | 4.5 | 53 | 1.6415 | -1.6415 | 2.8585 | 0.0000 | 0.0566 | 1.0000 | 0.0000 |
| shuffled | 5.0 | 10 | 2.0500 | -2.0500 | 2.9500 | 0.0000 | 0.0000 | 1.0000 | 0.0000 |

The dominant pattern is strong regression toward the middle: gold levels 1.0–1.5 are over-scored in all conditions; at gold 2.0 signed errors are full 0.104, names -0.127, shuffled 0.121; gold levels ≥2.5 are under-scored in all conditions, with signed errors at gold level 5.0 of full -1.90, names -2.60, shuffled -2.05.
