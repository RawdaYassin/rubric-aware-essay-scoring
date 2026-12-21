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
- [ ] Seal prediction manifests, actual runs and failure schedule.
- [ ] Execute baseline and analysis; record uncertainty, effects and human-reference coverage.
- [ ] Complete error/evidence audit, interpretation, limits, next experiment.
- [ ] Reproduction command and live demo tested; final report, slides and declaration verified; public repository access tested, no PII or credentials.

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
| 5 Analysis | 07 | Plan only |
| 6 Errors/evidence | 08 | Plan only |
| 7 Interpretation | 02, 07–08 | Prespecified rules; results pending |
| 8 Reproduce/demo | 09–10 | Plan only |

### Single-model amendment
Original checklist remains in effect. Additionally verify the selected 8B pinned revision, actual synthetic report and exact prompt variant, private authorized pilot, development precision/runtime tradeoff, repeat subset size, sealed test packet/manifest hashes, and final commit. No authorization or checklist completion is implied by the new templates.

**Held-out preparation status (21 December 2026, while development pilot review is pending):** simplified main-scoring eligibility is documented in the dated amendment: official final essays/labels are the target, exact raw-rater text correspondence is not required for main scoring, privacy/quarantine/near-duplicate exclusions remain, and stricter raw-rater linkage remains only for human reliability. Preliminary private held-out pool: 2,518 of 2,571 test records (53 privacy-flag quarantines, 0 near-duplicate candidates); public aggregates only. Development-only simulation for n=300/500 is recorded at `results/experiment/development_precision_simulation_300_500.json`; at central +0.05, n=300 gave 0.70 joint rejection (below proposed 0.80) and n=500 gave 0.94. Earlier candidate configuration `config/main_evaluation.candidate.json` (n=300, workers 2) is preserved; the approved T06 distributed configuration `config/main_evaluation.distributed.json` specifies 500 unique held-out essays total, Kaggle GPU 0/1 = 150 essays each with 25 repeated each, Colab GPU = 200 different essays with no additional repetitions, repeat subset 50 with 3 total runs, 600 scoring requests per GPU (1,800 total), Qwen3-8B, `explicit_json_v2`, batch 1, workers 3, seed 42 and a predesignated 300-essay Kaggle fallback for recorded operational failure before score inspection. No checklist item above is newly checked: pilot execution/review, precision/sample-size review, privacy/licensing/hosted clearance, approved test eligibility list, test packet/manifest/freeze and test authorization all remain open. No held-out packet, final sample or execution authorization exists.
