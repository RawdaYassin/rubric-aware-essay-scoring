# T07 human reliability reference

**Scope:** sealed held-out test split, predesignated 300-essay Kaggle operational fallback (`kaggle_fallback_300`). **Operational fallback reason:** Colab GPU quota exhaustion and inability to start a second Kaggle GPU session.

This report summarizes the human-human reliability analysis from the unchanged registered analysis (`results/experiment/final_analysis.json`) and the extended aggregate diagnostics (`results/experiment/final_error_analysis.json`). It contains only aggregate metrics; no individual rater rows, record keys, essay IDs or text are included.

## Linked subset

- **Analyzed subset:** n = 9 of the 300 fallback essays.
- **Frozen packet linkage:** 14 verified-linked rows in the frozen 500-essay packet.
- **Unexecuted complement:** the remaining 5 verified-linked rows are in the Colab 200-essay complement, which was not executed because Colab worker 2 was unavailable for the recorded operational reason. They are therefore outside this fallback analysis.
- **Selection:** the strict T01 validated-linkage/clean set. Inclusion required the official test split, `preliminary_clean` status, linked raw/final records, exact raw/final text correspondence, no privacy flag, valid on-grid individual analytic ratings, and a two-rater arithmetic average equal to all six released final criterion labels. This is distinct from the larger `main_scoring` analysis pool and is highly restrictive.
- **Verification:** the private human-reference file passed the script's binding checks (packet SHA-256 match, `verified_linkage: true`, unique linked keys, six-score shape, frozen score grid and rater average equals sealed gold). No unverifiable provenance claim is made here beyond that verified linkage.

## Human-human QWK and MAE

Bootstrap intervals are nominal 95% percentile intervals from 10,000 essay-resampling replicates. The subset is tiny, so all intervals are wide and several are unstable.

| Scope | n | QWK | QWK 95% CI | Undefined QWK replicates | MAE | MAE 95% CI |
| --- | --- | --- | --- | --- | --- | --- |
| Macro | 9 | 0.0499 | [−0.1782, 0.2935] | 394/10,000 (unstable) | 0.5000 | [0.2963, 0.7407] |
| Cohesion | 9 | 0.3415 | [−0.1739, 0.8235] | 53/10,000 | 0.3333 | [0.0000, 0.6667] |
| Syntax | 9 | 0.3415 | [0.0000, 0.8235] | 46/10,000 | 0.3333 | [0.0000, 0.6667] |
| Vocabulary | 9 | −0.2857 | [−0.6667, 0.1290] | 57/10,000 | 0.5556 | [0.1111, 1.0000] |
| Phraseology | 9 | 0.0000 | [−0.2353, 0.1747] | 266/10,000 (unstable) | 0.3333 | [0.0000, 0.6667] |
| Grammar | 9 | −0.0976 | [−0.7143, 0.5500] | 0/10,000 | 0.5556 | [0.2222, 0.8889] |
| Conventions | 9 | 0.0000 | [−0.4211, 0.2286] | 0/10,000 | 0.8889 | [0.6667, 1.0000] |

The macro QWK interval is flagged unstable under the preregistered >1% undefined-replicate rule; Phraseology also exceeds that threshold. The human-human macro QWK of 0.0499 is close to chance-level agreement and should not be treated as a stable estimate. Macro MAE is 0.5000, i.e. the two raters differ by half a score point on average across criteria.

## Contextual model-vs-individual-rater estimates (descriptive only)

These are point estimates on the same n = 9 subset. They are not formal tests, have no intervals, are not a like-for-like model-vs-average comparison and are not a ceiling. They are reported only to contextualize the human reference.

| Condition | n | vs rater A QWK | vs rater A MAE | vs rater B QWK | vs rater B MAE | vs final average QWK | vs final average MAE |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Full | 9 | 0.1140 | 0.9167 | −0.0471 | 0.8796 | 0.0465 | 0.8519 |
| Names | 9 | 0.0150 | 1.0741 | −0.0065 | 1.0185 | 0.0059 | 1.0278 |
| Shuffled | 9 | 0.1527 | 0.8241 | −0.0618 | 0.8056 | 0.0613 | 0.7593 |

The direction of these descriptive estimates is not consistent across raters, and the sample is far too small for condition comparisons. No human-ceiling or model-beats-human claim is warranted.

## Published contextual reference

The literature review extracted pre-adjudication Cohen's kappa values from Crossley et al. These are contextual only: they are Cohen's kappa from a different rating stage, not quadratic weighted kappa, and they are not an accuracy ceiling or a directly comparable reliability estimate.

| Criterion | Published pre-adjudication Cohen's kappa |
| --- | --- |
| Cohesion | 0.562 |
| Syntax | 0.559 |
| Vocabulary | 0.518 |
| Phraseology | 0.561 |
| Grammar | 0.593 |
| Conventions | 0.580 |

## Limitations

- Only 9 of the 300 fallback essays (14 of the frozen 500-essay packet) passed the strict linkage/cleanliness filter; 5 of the 14 are in the unexecuted Colab complement and are excluded here.
- The subset is selected on exact raw/final text correspondence, raw-average equality and absence of privacy flags. It is not representative of the 300 fallback essays, the frozen 500-essay packet or the full ELLIPSE test set.
- Bootstrap uncertainty is very wide and the macro QWK interval is unstable (394/10,000 undefined); Phraseology is also unstable (266/10,000 undefined). Per-criterion intervals should not be interpreted as precise.
- Human-human agreement is a contextual reliability reference, not a mathematical upper bound, not a like-for-like model-vs-average comparison and not a ceiling.
- The model-vs-individual-rater estimates are descriptive point estimates on n = 9 with no formal inference; they should not be used to rank conditions or claim human-level performance.
- No human reliability result should be generalized beyond this verified subset.

## Artifact pointers

- Registered metrics: `results/experiment/final_analysis.json` (`human_reference`).
- Extended human-reference aggregate: `results/experiment/final_error_analysis.json` (`human_reliability`).
- Generated table: `results/experiment/tables/t07_human_reliability.md`.
- Hypothesis decisions and overall interpretation: `results/experiment/T07_hypothesis_conclusions.md`.
- Verification and reproduction: `results/experiment/T07_verification_report.md`.
