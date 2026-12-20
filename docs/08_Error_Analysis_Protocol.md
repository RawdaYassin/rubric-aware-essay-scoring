# 08 — Error and evidence analysis protocol

## Quantitative investigations (after frozen predictions)
1. **By trait:** QWK, MAE, mean signed error, exact/within-half-point agreement, confusion matrix, variance/compression, failure rate. Distinguish Syntax vs Grammar and Vocabulary vs Phraseology without claiming independent constructs.
2. **By gold level:** all nine levels; report count, mean absolute/signed error, over-/under-scoring; combine sparse tails only if documented, retain original table. Error magnitudes: 0, .5, 1, 1.5, ≥2 points.
3. **By essay:** mean and maximum six-trait error; inspect large discrepancies, agreement across conditions, prompt and essay length bins, lexical diversity and rater disagreement when available; avoid exposing original text in public outputs. Use prespecified development-derived length quantiles and report group sample sizes. Demographic analyses are not a confirmatory fairness study, require adequate cell sizes/privacy and may be omitted.
4. **By condition:** score shifts and changes in error; compare aligned vs misaligned; a shift alone does not establish improvement or genuine rubric use.
5. **Confidence:** report empirical error vs confidence (e.g., fixed bins [0,.2), [.2,.4), [.4,.6), [.6,.8), [.8,1]); high-confidence severe errors (proposed confidence ≥.8, absolute error ≥2); coverage and calibration of a clearly defined event such as within .5 if sample supports it. Self-reported confidence is not a calibrated probability without validation.

## Exploratory discrimination diagnostics
Use joint score vectors and common valid IDs. These are descriptive measures, not additional confirmatory hypotheses. In freeze document the exact operational definitions; proposed:
- Error inter-correlation (EIC): mean off-diagonal Spearman correlation of signed criterion errors; show the matrix, mark undefined correlations. Correlated errors may reflect shared difficulty.
- Criterion mean deviation (CMD): per-essay mean absolute deviation of each criterion from its essay's six-trait mean, aggregated across essays; compare predicted vs human CMD to identify oversmoothing.
- Cross-criterion QWK matrix: prediction of displayed criterion i vs human criterion j; distinguish diagonal from off-diagonal concordance.
- Criterion alignment gap (CAG): mean diagonal minus mean off-diagonal QWK on a defined matrix with all values valid. High human trait correlations can weaken this diagnostic.
- Descriptor-following diagnostic: for each displayed criterion, compare its QWK with the human score of its shuffled source criterion vs its intended human score; contrast this difference under shuffled and full prompts. A relative shift is not proof of mechanism; correlated human traits and shared instructions may explain it.
- These operational names/definitions are study-specific proposals, not asserted exact reproductions of paper metrics. If time is constrained, prioritize challenge-mandated trait, level, essay, and quote checks.

## Automated evidence check on every available output
Record exact substring matches for every quote against original decoded essay; report quote-level and record-level authenticity. Record separate whitespace/case-normalized matching for diagnostics only. Empty, invented, transformed, out-of-essay quotes fail exact authenticity. Flag repeated/reused quotes within an essay across criteria/conditions for inspection (reuse may be legitimate). Check missing justification/confidence and schema fields. Exact match is necessary for verbatim grounding, but does not establish relevance or score support. Do not treat exact-match rate as explanation validity.

## Manual evidence review
Proposed stratified random manual sample: 144 criterion records = 2 from each available model × condition × trait cell (4×3×6×2), run 1, selected with prespecified seed after prediction freeze; if fewer models/cells, report actual n and missing cells. Include invalid outputs in sampling frame and rate absence transparently. Separate targeted error sample of up to 36 records: e.g., severe high-confidence errors, unsupported/exact-match failure, unusually large condition score shifts, and contrasting examples, prespecified allocation and deterministic tie breaks before reading examples. Do not pool targeted records with random sample to calculate general rates.

Blind model, condition and human score where possible; criterion and assigned score plus original authentic rubric and essay must be available to assess evidence. Justifications may reveal condition; disclose partial blinding. One candidate annotation pass is feasible; if a second independent eligible reviewer would violate the work-alone requirement, do not recruit them. Report single-annotator subjectivity and exact scoring checklist.

| Dimension | 0 | 1 | 2 |
|---|---|---|---|
| Authenticity | No verifiable quote | Some exact, some not | All quotes exact |
| Relevance | Not related to target criterion | Indirect/limited | Clearly criterion-relevant |
| Support | Claim unsupported by quote | Partial/suggestive | Quote materially supports claim |
| Score consistency | Evidence inconsistent with assigned level | Ambiguous or limited | Reasonably consistent given essay and rubric |
| Criterion specificity | Generic/other criterion | Mixed | Distinct target-criterion rationale |

Record reason, evidence location privately, quote status, and missing/not-assessable flags; criteria needing whole-essay context (e.g., cohesion) cannot be certified by a short snippet alone. Show anonymized/sanitized paraphrases in report where allowed, not raw student PII. Use separate counts and percentages by dimension/model/condition, not a single opaque explanation score. Evidence checks complement, not substitute for, score agreement.

## Interpretation checklist
For each hypothesis: conclusion, effect/CI/p and coverage; plausible competing explanations (length, instructions, wrong descriptors recognized, overlap, weak generation adherence, compression, public training exposure, human uncertainty, selection); actual examples of errors and evidence failures; next experiment motivated by observed limitations. Candidate next study: repeat across alternative preregistered derangements or a length-matched neutral rubric control to isolate semantic alignment further. Do not claim classroom deployment readiness.
