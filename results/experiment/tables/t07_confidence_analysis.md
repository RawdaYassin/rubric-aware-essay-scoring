# T07 confidence analysis

Criterion-level self-reported confidence from run-1 eligible responses. Bins are fixed [0,.2), [.2,.4), [.4,.6), [.6,.8), [.8,1.0]. Within-half-point agreement is the operational calibration event; confidence is self-reported and is not a validated probability. Observed values ranged from 0.70 to 0.95 (Names up to 0.90); bins with zero criterion cells in all conditions are omitted.

| Condition | Confidence bin | Cells | Fraction | Mean conf | MAE | Exact | Within 0.5 | Gap (conf − within 0.5) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| full | [0.6, 0.8) | 6 | 0.003 | 0.725 | 1.000 | 0.000 | 0.500 | 0.225 |
| full | [0.8, 1.0] | 1794 | 0.997 | 0.884 | 0.835 | 0.137 | 0.455 | 0.429 |
| names | [0.6, 0.8) | 137 | 0.077 | 0.701 | 0.934 | 0.124 | 0.453 | 0.249 |
| names | [0.8, 1.0] | 1639 | 0.923 | 0.840 | 1.060 | 0.084 | 0.296 | 0.544 |
| shuffled | [0.6, 0.8) | 39 | 0.022 | 0.700 | 0.564 | 0.205 | 0.718 | -0.018 |
| shuffled | [0.8, 1.0] | 1761 | 0.978 | 0.866 | 0.800 | 0.162 | 0.493 | 0.373 |

## High-confidence severe errors and correlation summary

| Condition | Cells | Mean conf | Range | High-conf severe errors | High-conf cells | Severe rate \| high conf | Overall cell fraction | Spearman conf vs \|error\| | Exploratory ECE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| full | 1800 | 0.884 | 0.70–0.95 | 79 | 1794 | 0.044 | 0.044 | 0.083 | 0.428 |
| names | 1776 | 0.830 | 0.70–0.90 | 189 | 1639 | 0.115 | 0.106 | -0.018 | 0.522 |
| shuffled | 1800 | 0.863 | 0.70–0.95 | 80 | 1761 | 0.045 | 0.044 | 0.181 | 0.366 |

High-confidence severe errors are confidence ≥0.8 with absolute error ≥2.0. Confidence is only weakly associated with absolute error and is negatively associated with predicted/gold scores in these data (see JSON); it should not be interpreted as calibrated certainty.
