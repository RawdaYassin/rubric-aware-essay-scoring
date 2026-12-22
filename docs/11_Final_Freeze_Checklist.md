# 11 — Pre-experiment readiness and final freeze checklist

## Approved research design (documented)
- [x] Challenge question 1 selected and scoped research gap from eight reviewed papers.
- [x] Directional H1 and H2, primary model, endpoint and comparative conditions.
- [x] Paired common test sample design, official holdout ≥20%, simple mean baseline.
- [x] Proposed models, zero-cost priority, repeat design and synthetic/development feasibility plan.
- [x] Canonical rubric/score/evidence output requirements and shuffled control method.
- [x] Paired statistical test, CIs/effect sizes, human reliability plan, failure sensitivity and interpretation/refutation.
- [x] Error analysis by trait/level/essay and quote support plan.
- [x] Reproduction, demo, submission and transparent AI disclosure plan.
- [x] Descriptive split/schema/raw linkage audit (no scoring).

## Before any inference or model experiment
- [ ] Candidate reviews initial registration and chronology; preserves local initial Git commit in their own repository (remote publication optional at this stage, commit required by challenge).
- [ ] Verify dataset and rubric provenance/authorization and processing rules. No external endpoint receives essay text before privacy/terms gate.
- [ ] Implement mock-tested common scorer, rubric extraction and prompt validation, secure data loader, runner, logging/recovery.
- [ ] Record benchmarking seeds and development pilot selection before running; no test model access.

## Before held-out test scoring
- [ ] Verify actual open-weight model identifiers, revisions, licenses, access, hardware compatibility and generation mode. Record dependency/device versions and exact backend settings.
- [ ] Synthetic benchmark and dev-only pilot complete; actual throughput, VRAM, format success, all-arm context and token cap; feasibility budget and free GPU quota documented.
- [ ] Development-only simulation done; central scenario/error assumptions, uncertainty target, sample size/candidate outcomes and budget tradeoff recorded.
- [ ] Verify final data hashes; near-duplicate and privacy eligibility audit complete; resolve/handle license conflict and hosted terms conservatively. Private raw rater linkage protocol and exclusion criteria frozen.
- [ ] Final shared sample size and explicit rule if below target, stratification bins/sparse-cell allocation, seed/RNG version, ordered test IDs and repeat subset manifest hashes frozen. No score-directed changes. Optional primary expansion decision and primary analysis-set definition made now.
- [ ] Canonical rubric JSON 30 descriptors verified; exact three generated rubric payloads, mapping and all rendered prompt/schema hashes checked and committed, maximum context policy without truncation.
- [ ] Model schedule/order, batch/retry limits, repeat config, minimum coverage threshold, undefined-QWK policy, confidence/event interpretation, analysis seeds and exact baseline settings recorded.
- [ ] Analysis script validated with mock/synthetic data; no test gold accessible to inference; planned results schema and frozen predictions workflow in place.
- [ ] Commit dated final registration amendment; freeze configuration/manifest hashes and confirm no held-out output seen yet. Any changes after this point are dated and treated as deviations/exploratory where relevant.

## After experiments (not preconditions for implementation)
- [x] Seal prediction manifests, actual runs and failure schedule. (22 Dec 2026: sealed Kaggle workers 0/1 bundle verified/imported privately; frozen 500-essay manifests and partial-run counts/fallback reason recorded in `main_execution_report.json`; raw artifacts remain private.)
- [x] Execute baseline and analysis; record uncertainty, effects and human-reference coverage. (22 Dec 2026: unchanged registered analysis on sealed 300-essay Kaggle fallback; 10,000 bootstrap/permutation replicates, Holm tests, baseline comparison, repeat consistency, n=9 human-reference reference with documented instability; `results/experiment/T07_statistical_results_summary.md`.)
- [x] Complete error/evidence audit, interpretation, limits, next experiment. (22 Dec 2026: quantitative trait/gold-level/essay/confidence/exact-quote audit complete in `results/experiment/T07_error_analysis.md`; qualitative manual evidence review explicitly unavailable because raw quotes/justifications/T03 stores were not exported before session expiry, not fabricated; limitations and next-experiment directions recorded.)
- [ ] Reproduction command and live demo tested; final report, slides and declaration verified; public repository access tested, no PII or credentials. (T07 analysis reproduction commands are recorded and tested locally; live demo, final report/slides, AI declaration finalization and public repository access remain separate outstanding deliverables.)

**Decision gate:** the project is ready to start implementation of the pre-experiment infrastructure. It is not yet ready for held-out scoring. Remaining runtime/data checks are planned feasibility gates, not new research questions.

**T01 status (20 December 2026):** T01 data infrastructure is implemented and validated locally (loader/hash/schema/grid/split validation, quality/leakage audit, descriptive EDA, human-rater linkage/privacy audit, deterministic sampling/manifest utilities, synthetic unit tests and local-corpus integration tests). No box above is newly checked by T01: cloud/hosted processing and privacy/licensing review, scorer/rubric/pilot/simulation work, final eligibility/exclusion rules, human reliability rule and held-out manifest freeze remain open. See [T01 Data Infrastructure](implementation/T01_Data_Infrastructure.md).

**T02 status (20 December 2026):** T02 rubric extraction, condition generation and prompt builder are implemented and validated locally: source DOCX hash verified, 30/30 descriptors extracted and re-verified, deterministic full/names/shuffled payloads and 18 integrity checks passing, exact shared templates/response contract and backend-independent builder tested, and T01 dev-only loader/path containment hardened. Canonical descriptor JSON and descriptor-bearing payloads remain Git-ignored `results/private/rubric/` because licensing is unresolved; public provenance/integrity hashes are provisional pending final freeze. No box above is newly checked by T02: response parser/validator, mock scorer, inference runner, privacy/license clearance, development-only feasibility/token policy, final prompt/rubric/schema freeze, eligibility/human-linkage rules, sample/manifest freeze and dated final amendment remain open. No model scoring, pilot or held-out inference has run. See [T02 Rubric and Prompt Generation](implementation/T02_Rubric_and_Prompt_Generation.md).

**T03 status (21 December 2026):** T02 regression corrections are complete: condition payloads are bound to verified SHA-256 hashes with expected/actual checks, full/shuffled substitution and descriptor tampering fail closed before scoring, resolved public output components reject raw/private access including indirect symlinks, and scoring configuration identity includes rubric, condition, mapping, prompt-template and response-contract hashes. T03 scorer core/result schema is implemented and mock-tested: strict deterministic parsing, six-criterion score/format/evidence validation, exact vs normalized quote diagnostics, privacy-safe result serialization and at-most-one-attempt retry/selection policy. No inference adapter, model call, pilot, held-out scoring or model results exist; all pre-inference/final-freeze gates above remain open. No box above is newly checked by T03. See [T03 Scorer Core](implementation/T03_Scorer_Core.md).

## Challenge compliance mapping
| Brief requirement | Where documented | Execution status |
|---|---|---|
| 1 Literature/gap | 01–02 | Synthesis complete |
| 2 Pre-register | 03, amendments, initial local Git commit | Initial drafted; candidate review and final amendment pending |
| 3 Design and split | 04–05, 07 | Design specified; sample/feasibility freeze pending |
| 4 Scorer | 06 | Core implemented and mock-tested (T01 data loader/audit/sampling utilities; T02 rubric extraction, controlled conditions, response contract and prompt builder; T03 verified scoring configuration, deterministic response parser/validator, result schema and separate score/evidence failures; no inference adapter or model call yet) |
| 5 Analysis | 07 | Completed on sealed 300-essay Kaggle fallback via unchanged registered code (`final_analysis.json`, `T07_statistical_results_summary.md`): H1 supported, H2 not supported |
| 6 Errors/evidence | 08 | Quantitative trait/level/essay/confidence/exact-quote analysis completed (`final_error_analysis.json`, `T07_error_analysis.md`); qualitative manual evidence review unavailable (raw quotes/justifications not exported); optional docs/08 discrimination diagnostics out of reduced scope |
| 7 Interpretation | 02, 07–08 | Prespecified rules applied and documented with limitations, baseline/repeat/human-reference caveats and next-experiment directions in T07 summaries and implementation record |
| 8 Reproduce/demo | 09–10 | T07 analysis reproduction commands recorded; live demo, final report/slides and declaration verification pending |

### Single-model amendment
Original checklist remains in effect. Additionally verify the selected 8B pinned revision, actual synthetic report and exact prompt variant, private authorized pilot, development precision/runtime tradeoff, repeat subset size, sealed test packet/manifest hashes, and final commit. No authorization or checklist completion is implied by the new templates.

**Final freeze status (21 December 2026):** development pilot completed and verified/reviewed (`results/experiment/development_pilot_report.json`); 60/60 score-eligible, 20/20 complete three-arm coverage, 59/60 schema-compliant, 0 regenerations/transport retries, ~29 min max recorded worker duration; evidence-validation limitation: only 32/60 run-1 responses had all six exact evidence quotes and no quality metrics were computed. The revised 2,518-ID `main_scoring` pool was locally reviewed (53 privacy-flag quarantines, 0 near-duplicate candidates) and the stratified 500-essay packet was generated and verified: Kaggle GPU 0/1 = 150 unique essays each with 25 repeated each, Colab GPU = 200 different essays with no repetitions, 600 requests per worker / 1,800 total, disjoint essays, predesignated 300-essay Kaggle fallback. Private Kaggle+Colab authorization and dated final freeze are recorded; `T06_Frozen_Test_Packet.zip` contains exactly `scorer_packet.json`, `experiment_authorization.json` and `final_freeze_receipt.json`. At final-freeze time no held-out inference had been executed and gold/manifests/IDs remained local. Original preregistration remains unchanged.

**T07 final analysis status (22 December 2026):** held-out inference was executed externally on Kaggle workers 0 and 1 only; Colab worker 2 was unavailable for the recorded operational reason `Colab GPU quota exhaustion and inability to start a second Kaggle GPU session.` The sealed worker bundle was verified/imported privately and the predesignated nested 300-essay Kaggle fallback was consolidated and analyzed with the unchanged registered code: 300 unique essays, 1,200 scheduled requests, 1,192 score-eligible, 296/300 complete three-condition essays (98.67%), 50 repeated essays, 8 regenerations/0 recovered/0 transport retries (all failures Names). H1 (full vs names) supported (Δ macro QWK +0.0898, nominal 95% CI [0.0569, 0.1217], Holm p=0.00020); H2 (full vs shuffled) not supported (Δ −0.0268, nominal CI [−0.0492, −0.0048], Holm p=0.99020; direction contradicted, no equivalence claim). Public aggregates, 11 tables, 7 figures and summaries are in `results/experiment/`; method/reproduction/limitations in [T07 Final Statistical Analysis](implementation/T07_Final_Statistical_Analysis.md). Qualitative manual evidence review is unavailable (raw quotes/justifications/T03 stores not exported before Kaggle session expiry) and human-linked reliability is only n=9/300 with unstable macro-QWK bootstrap. Private bundle, predictions, gold, human reference and scoring stores remain Git-ignored; no inference was rerun and no methodology/rubric/scorer code was changed.
