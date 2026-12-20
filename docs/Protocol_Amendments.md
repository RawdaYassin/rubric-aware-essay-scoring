# Protocol amendment log

Preserve initial Git history. Do not backdate changes. Add one dated entry per material decision; make a commit before executing changed configuration. Record whether any held-out essays, scores, predictions, or metrics were accessed at time of amendment. Changes made after viewing test outcomes are reported as deviations and, where relevant, exploratory.

## Initial consolidation — 2026-12-20 (Cairo)
- Source: approved planning conversation and supplied challenge PDF, eight-paper literature review, ELLIPSE data archive, rubric DOCX.
- Descriptive data checks rerun; no model scoring or prompt experiments performed by this documentation task.
- Fixed commitments: H1/H2, primary model, three paired conditions, official split, macro QWK, paired permutation/Holm, bootstrap, evidence audit and zero-cost resource constraint.
- Operational proposals added in drafting: exact seed-42 derangement, deterministic sampling implementation and provisional strata, initial prompt wording, analysis seeds, proposed coverage/undefined-QWK thresholds, simulation precision target, and manual review operational definitions. These specify the approved design but must be verified/reviewed at final freeze, not represented as additional explicitly approved earlier decisions.
- Unresolved: measured feasibility and actual free quotas, checkpoint/access and revision pins, source licensing/hosted terms, privacy and near-duplicate eligibility, conservative human linkage rule, exact n/strata/order/repeat IDs, final prompt/schema/token cap, exact baseline grid, analysis config, demo path. No held-out scoring permitted until resolved or scope narrowed transparently.

## T01 data infrastructure operational decisions — 2026-12-20 (Cairo)
- Commit or previous protocol hash: initial history preserved (`f7c5d29`, `6cb7c77`); `config/protocol.initial.json` unchanged.
- Reason (feasibility/data integrity/bug/other): implement reproducible, leakage-aware T01 loading, audit, EDA, human-rater linkage/privacy audit and deterministic sampling utilities.
- Evidence available at decision time: supplied ELLIPSE files, documented checks in `docs/04_Dataset_Audit_and_EDA.md`, and descriptive aggregate audit/EDA/linkage outputs in `results/`.
- Test essay/prediction/outcome access: no held-out model scoring, predictions or evaluation metrics were produced. Test-partition labels were read only for descriptive integrity/EDA/linkage aggregates as authorized in `docs/04`; no prompts, thresholds, models, exclusions or sample outcomes were selected on test labels. No held-out sample was selected or frozen.
- Previous setting: initial protocol proposed deterministic seed-42 sampling, provisional proficiency strata, near-duplicate/privacy eligibility review and conservative human linkage handling without an implementation.
- New setting (operational details only):
  - Exact text preservation anchored by `text_content_sha256` (8-byte big-endian UTF-8 byte length + UTF-8 bytes per text in row order) recorded in `config/data_manifest.json` (`sha256 caf70c3ca21142a7f41950b78463f2c908c48df7f3ce897ecde175aa05e624df`); CSV read as strings without NA conversion; required values fail closed except documented single missing `SES` test value.
  - `normalize_text_basic` = `strip`, lowercase, collapse whitespace runs to one ASCII space; diagnostic duplicates/linkage only, never edits stored text.
  - Near-duplicate candidates: word 5-shingles from `[a-z0-9']+`, 64-bit `blake2b` person `aes-nd-v1`, exact Jaccard, deterministic prefix filtering at threshold 0.5, flagged for review only, never deleted; parameters in `config/audit.json` (`sha256 4d230da04e70136caeec4651e07ea0b7bb276e9c9ac7cd7bfa94ec151e448184`).
  - Preliminary eligibility in `config/audit.json`: quarantine reasons `privacy_flag_positive`, `missing_raw_link`, `duplicate_raw_identifier`, `invalid_or_missing_raw_rating`; non-blocking review reasons `raw_text_not_exact`, `raw_average_disagrees_with_final_label`. Preliminary only; final eligibility/exclusion rules, manual privacy review and hosted-processing clearance remain to be frozen before held-out inference.
  - Sampling: master seed 42 preserved; per-purpose/stratum seeds derived as first 8 bytes (big-endian) of SHA-256 of `"|".join([master_seed, *labels])`; Python `random.Random` (MT19937, seed version 2) with lexicographically sorted IDs and `sample(sorted_ids, k)`; proportional largest-remainder allocation with deterministic lexical tie-breaks; manifest hashes/verification implemented; sparse-cell pooling rule, final stratum binning, sample size and held-out manifest intentionally deferred to the final-freeze amendment.
  - Public outputs are aggregate JSON/Markdown/PNG only; restricted per-record linkage/quarantine ledgers remain in Git-ignored `results/private/audit/`; no raw essay text is written to ledgers or logs; no external upload.
- Effect on hypothesis, sample, metric, tests or interpretation: none to confirmatory hypotheses, metrics or tests; no human reliability benchmark (QWK/MAE) computed. Preliminary eligibility counts are audit flags, not final exclusions.
- Confirmatory or exploratory: operational/exploratory data-infrastructure decisions only.
- Actual implementation and configuration hashes: `config/protocol.initial.json` `c0c62469c6a08d66d190cf386809add8cb3848260b685ed85951709ff60ecdfa`; `config/data_manifest.json` and `config/audit.json` as above; implementation record `docs/implementation/T01_Data_Infrastructure.md`; verified test results recorded there (unit and local-corpus integration tests).
- Candidate review/commit: candidate review of final-freeze checklist items still required before any inference; T01 committed in meaningful sequence without rewriting initial history; no push.

## Amendment template (copy before each change)
- Date and time (Cairo):
- Commit or previous protocol hash:
- Reason (feasibility/data integrity/bug/other):
- Evidence available at decision time:
- Test essay/prediction/outcome access: none / specify exactly
- Previous setting:
- New setting:
- Effect on hypothesis, sample, metric, tests or interpretation:
- Confirmatory or exploratory:
- Actual implementation and configuration hashes:
- Candidate review/commit:
