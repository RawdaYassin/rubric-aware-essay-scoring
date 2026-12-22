# T07 human inter-rater reliability on verified linked subset

**Analyzed subset size:** n = 9 of the 300 fallback essays (14 of the frozen 500-essay packet). The subset is the strict T01 validated-linkage/clean set and is much smaller than the 300-essay analysis sample. Human-human metrics use the two individual raters on the same verified subset; they are contextual reliability references, not a mathematical ceiling or a like-for-like model-average comparison.

## Human-human QWK and MAE (verified subset)

| Scope | n | QWK | QWK 95% CI | MAE | MAE 95% CI |
| --- | --- | --- | --- | --- | --- |
| Macro | 9 | 0.0499 | [-0.1782, 0.2935] | 0.5000 | [0.2963, 0.7407] |
| Cohesion | 9 | 0.3415 | [-0.1739, 0.8235] | 0.3333 | [0.0000, 0.6667] |
| Syntax | 9 | 0.3415 | [0.0000, 0.8235] | 0.3333 | [0.0000, 0.6667] |
| Vocabulary | 9 | -0.2857 | [-0.6667, 0.1290] | 0.5556 | [0.1111, 1.0000] |
| Phraseology | 9 | 0.0000 | [-0.2353, 0.1747] | 0.3333 | [0.0000, 0.6667] |
| Grammar | 9 | -0.0976 | [-0.7143, 0.5500] | 0.5556 | [0.2222, 0.8889] |
| Conventions | 9 | 0.0000 | [-0.4211, 0.2286] | 0.8889 | [0.6667, 1.0000] |

**Instability:** 394/10000 macro-QWK bootstrap replicates were undefined and the macro QWK interval is flagged unstable by the preregistered >1% rule; Phraseology also exceeded the threshold (266/10000 undefined). Per-criterion intervals are very wide because n is tiny.

## Contextual model vs individual rater point estimates (same subset, descriptive only)

| Condition | n | vs rater A QWK | vs rater A MAE | vs rater B QWK | vs rater B MAE | vs final average QWK | vs final average MAE |
| --- | --- | --- | --- | --- | --- | --- | --- |
| full | 9 | 0.1140 | 0.9167 | -0.0471 | 0.8796 | 0.0465 | 0.8519 |
| names | 9 | 0.0150 | 1.0741 | -0.0065 | 1.0185 | 0.0059 | 1.0278 |
| shuffled | 9 | 0.1527 | 0.8241 | -0.0618 | 0.8056 | 0.0613 | 0.7593 |

## Published contextual reference (not comparable QWK)

| Criterion | Published pre-adjudication Cohen's kappa |
| --- | --- |
| Cohesion | 0.562 |
| Syntax | 0.559 |
| Vocabulary | 0.518 |
| Phraseology | 0.561 |
| Grammar | 0.593 |
| Conventions | 0.580 |

Published values are from Crossley et al. as extracted in the literature review; they are pre-adjudication Cohen's kappa from a different rating stage, not quadratic weighted kappa and not an accuracy ceiling.

## Limitations

- Only 9 of the 300 fallback essays (14 of the frozen 500-essay packet) passed the strict linkage/cleanliness filter; the analyzed subset is tiny.
- Subset selection is highly restrictive (exact raw/final text correspondence, raw-average equality, no privacy flag), so it is not representative of all 300 fallback essays.
- Bootstrap uncertainty is very wide; 394/10000 macro-QWK bootstrap replicates were undefined and the macro QWK estimate is flagged unstable (>1% undefined), with Phraseology also unstable (266/10000 undefined).
- Human-human agreement is a contextual reliability reference, not a mathematical upper bound or a like-for-like model-vs-average comparison.
- The remaining 5 verified linked rows belong to the unexecuted Colab 200-essay complement and are outside this fallback analysis.
- No human reliability result should be generalized to the full ELLIPSE test set or interpreted as a ceiling.

