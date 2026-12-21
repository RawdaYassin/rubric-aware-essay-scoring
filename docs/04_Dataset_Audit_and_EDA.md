# 04 — Dataset audit and EDA

## Dataset provenance
ELLIPSE contains independent computer-written essays by English-language learners in US grades 8–12 from 44 prompts, scored by expert raters using a five-level rubric. The paper describes an initial 8,890 essays retained as 6,482 after reliability filtering. Final labels average two ratings and allow half-points. The overall score is separately rated; it is not an average of the six analytic criteria. The study evaluates these six criteria, not the holistic score.

## Verified file checks (20 December 2026, supplied ELLIPSE-Corpus.zip)
No model inference was involved. CSV shape, score grid, ID/text overlap, raw links and flags were checked directly. Exact file hashes are reproducibility anchors.

| Dataset file | Rows | Columns | SHA-256 |
|---|---:|---:|---|
| ELLIPSE_Final_github_train.csv | 3,911 | 26 | 782344e99668a3ff508d7410c0eb6e36da70f3b28f81c96e367f1ca04924b06c |
| ELLIPSE_Final_github_test.csv | 2,571 | 26 | 7e990c6392a9df9554d15bdd22f0b568d19095cd6676ad39cb1eaa69c977ed7a |
| ellipsis_raw_rater_scores_anon_all_essay.csv | 8,890 | 21 | 6972b8a960fc9f1986046aacef18792438bf90326ec55a89272932453e2f519b |
| supplied ELL_Rubrics.docx | — | — | 0c0ac5dfa6ae89c9c99ffe483c13ea4a57e8152a1472797e1fe361c2c203efdc |

Official test fraction = 2,571/6,482 = 39.66%, exceeding 20%. Development fraction = 60.34%. Evaluation may use a prespecified subset of that held-out set; all unselected test essays remain held out, not reassigned to development.

| Audit | Development | Test |
|---|---:|---:|
| Unique writing prompts | 44 | 44 |
| Duplicate IDs | 0 | 0 |
| Duplicate exact texts | 0 | 0 |
| Duplicate lowercase/whitespace-normalized texts | 0 | 0 |
| Missing essay/analytic labels | 0 | 0 |
| Missing SES | 0 | 1 |
| Analytic score grid | 1–5 by 0.5 | 1–5 by 0.5 |
| ID linked to raw rater file | 3,897/3,911 | 2,571/2,571 |

No ID, exact-text or lowercase/whitespace-normalized-text overlap between the two final partitions. This is not a near-duplicate, student-level or pretraining contamination audit. No author identifier was observed in these schemas; student-level independence cannot be guaranteed. Both partitions contain the same number of distinct prompts; cross-prompt generalization is not the study objective.

## Actual columns
Final train/test: text_id_kaggle, full_text, gender, grade, race_ethnicity, num_words, num_words2, num_words3, num_sent, num_para, num_word_div_para, MTLD, TTR, Type, Token, task, SES, prompt, Overall, Cohesion, Syntax, Vocabulary, Phraseology, Grammar, Conventions, set.

Raw: Filename, text_id_kaggle, Text, Rater_1, Overall_1, Cohesion_1, Syntax_1, Vocabulary_1, Phraseology_1, Grammar_1, Conventions_1, Identifying_Info_1, Rater_2, Overall_2, Cohesion_2, Syntax_2, Vocabulary_2, Phraseology_2, Grammar_2, Conventions_2, Identifying_Info_2.

Use final full_text and original writing prompt only as scorer content; essay ID is bookkeeping outside the prompt. Preserve original spelling, punctuation, casing and paragraph breaks. Do not send demographic, lexical feature, reference label, or rater metadata to the scorer. Use labels solely for baseline fitting (development), sealed sampling and post-prediction evaluation. The raw file is for reliability linkage/eligibility and privacy checks, not scorer text.

## Human rater linkage discrepancy
Raw rows: 2,408 missing text_id_kaggle; non-null IDs unique. Test-to-raw links exist for all 2,571, but only 78 matched texts are character-for-character equal. Do not assume an explanation for differences without evidence.

| Criterion | Raw pair arithmetic mean equals released final score (out of 2,571) |
|---|---:|
| Cohesion | 2,529 |
| Syntax | 2,522 |
| Vocabulary | 2,540 |
| Phraseology | 2,526 |
| Grammar | 2,525 |
| Conventions | 2,524 |

Two raw identifying-information flags: 16 and 42 positive in the matched test records; overlap 5, union 53. Flag presence is not proof that final released text contains PII. The discrepancy between raw and final versions must be audited, not silently ignored. Exclude flagged test texts from hosted inference unless approved privacy review confirms their safety; prefer locally controlled processing and do not upload raw text. For all eligible final texts, run a consistent privacy/near-duplicate check before sampling; quarantine rather than edit silently. Report exclusions/coverage and potential selection bias. Never publish raw student texts, flags linked to IDs, or unredacted model quotes.

### Simplified main-scoring eligibility rule (amended 2026-12-21)
Main held-out scoring uses the official final ELLIPSE essays and final labels as the evaluation target. Exact raw-rater text correspondence and raw-average-vs-final-label agreement are provenance diagnostics, not eligibility requirements for main scoring. Retain privacy-flag, preliminary quarantine (missing/duplicate raw link and invalid/missing raw rating) and cross-partition near-duplicate exclusions, with manual review before packet generation. The stricter raw-rater linkage requirements remain in force only for human-reliability estimation: linked records with exact text correspondence, valid individual raw ratings, no privacy flag and raw averages agreeing with final labels. See the dated amendment in `docs/Protocol_Amendments.md`; final eligibility approval and sampling remain pending.

Reliability protocol: validate unique ID, raw individual scores and rating range, text correspondence after documented normalization (e.g., whitespace/case) and averaged-label agreement per criterion. Investigate revisions/formatting without assuming raw rating stage. Use a conservative linked subset for human-human QWK/MAE, state exact rule and coverage, pairwise compare on the same eligible IDs as feasible. If text correspondence cannot be established, report published human Cohen's kappa separately and state the limitation rather than claim a numeric directly comparable ceiling.

## License and responsible handling
Challenge brief states CC BY-NC-SA 4.0; supplied repository README states CC BY 4.0. This conflict is verified in the provided files. Apply conservative noncommercial and attribution handling, do not redistribute source essays/rubrics/quotes until license and data terms are clarified. Verify hosted service processing/retention terms and notebook visibility before submitting any student essay. Never send raw rater text. Public repo: code, hashes, aggregate metrics, approved privacy-safe predictions/manifests only; retain raw outputs privately with restricted access.

## EDA to complete before final freeze
Descriptive checks only (no scoring): official split counts by prompt, proficiency bins, criterion/overall distributions, length quantiles incl. token lengths, pairwise human trait relationships, near-duplicate leakage audit, privacy eligibility, demographic missingness/limits. Do not use test EDA to optimize prompts or model choices. Generate development distributions for simulation. Freeze dataset and eligibility hashes and report selected sample's representativeness after manifest commitment.
