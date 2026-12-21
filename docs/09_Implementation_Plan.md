# 09 — Implementation plan and acceptance gates

## Current boundary
This repository contains research planning, initial registration and the validated T01/T02/T03 implementation (data loader/hardening, quality/leakage audit, descriptive EDA, human-rater linkage/privacy audit, deterministic sampling utilities, official rubric extraction, controlled rubric conditions, shared response contract and deterministic prompt builder, verified scoring configuration identity, deterministic response parser/validator and result schema, synthetic unit tests and local-corpus integration tests). See [T01 Data Infrastructure](implementation/T01_Data_Infrastructure.md), [T02 Rubric and Prompt Generation](implementation/T02_Rubric_and_Prompt_Generation.md) and [T03 Scorer Core](implementation/T03_Scorer_Core.md) for verified outputs, commands and limitations. No model dependencies, inference functions, model scoring or experimental results exist yet. Each next task should be verified independently; avoid claiming tests ran when only specifications exist.

| Sequence | Engineering task | Required acceptance evidence |
|---:|---|---|
| 1 | Data loader/audit and privacy gate | **T01 implemented and validated locally (20 Dec 2026)** — hashes match source, columns/grid verified, split intact; no labels in scorer input; near-duplicate screening and preliminary eligibility rules implemented with restricted raw data. Final eligibility/exclusion rules and privacy/licensing clearance remain held-out freeze gates (docs/11). |
| 2 | Canonical rubric JSON + arm generator | **T02 implemented and validated locally (20 Dec 2026)** — exactly six×five official cells extracted and re-verified against DOCX (`SHA-256 0c0ac5...`); deterministic full/names/shuffled payloads with fixed preregistered mapping, same names/order/grid, whole blocks once, no fixed points, 18 integrity checks, exact shared templates/contract and prompt parity tests passing; descriptor-bearing outputs remain Git-ignored pending licensing/freeze |
| 3 | Scorer core and result schema | **T03 implemented and validated locally (21 Dec 2026)** — verified scoring configuration identity (rubric/condition/mapping/prompt/response-contract hashes), expected/actual payload-hash checks before scoring, deterministic single-object parse with one-fence removal, strict six-criterion score/confidence/justification/quote validation, separate score/format/evidence failures, privacy-safe result serialization, at-most-one-attempt retry/selection policy and 10 synthetic mock-response tests incl. invalid grid, missing fields, malformed JSON, hallucinated quote, unicode/newline; no inference adapter or model call |
| 4 | Inference adapters and runner | Fixed config, retry and resume tests, logs, no API spend, same sample/order across conditions, no test label access, private raw output; backend availability recorded |
| 5 | Synthetic benchmark | Timing, memory, token, batch, schema and checkpoint measurements; actual model revisions and configuration |
| 6 | Development-only pilot | 20–30 essays, fixed candidate templates; validate format/memory/latency and recoverability; record fixes without selecting on accuracy |
| 7 | Power/precision simulation and sample feasibility | Dev-only simulation script/results, execution budget, chosen sample size/strata and repeat subset/failure rules; commit dated final amendment |
| 8 | Held-out manifest and experiment | All gates signed, test IDs frozen, no test outcomes used for changes; paired first runs + repeat subset, checkpointed |
| 9 | Analysis and baselines | Correct metric unit tests (perfect/nondegenerate, constant, reversed, undefined); joint bootstrap/permutation, Holm, failure reporting, IRR validated subset and baseline outputs |
| 10 | Error/evidence review | Automatic checks, blinded manual sample/targeted examples, score-level/criterion/essay findings |
| 11 | Results reproduction + demo | Fresh environment can regenerate public-safe tables/figures from sealed predictions; live scorer works on novel essay with explicit model label |
| 12 | Deliverables | ≤6-page report, ≤10 slides, repository setup, AI declaration, interview rehearsal; clear limitations and honest incomplete runs |

## Proposed repository layout after implementation
```
docs/                   # protocol, decision history, implementation/T01_Data_Infrastructure.md and T02_Rubric_and_Prompt_Generation.md
config/                 # verified data/rubric manifest and parameters; future model/prompt/analysis settings
src/aes/                # data/rubrics/prompts (implemented); scorer, inference, statistics (planned)
tests/                  # synthetic unit tests + local-corpus integration tests (implemented through T02)
scripts/                # validate/audit/eda/linkage/rubric extraction+conditions (implemented); benchmark, freeze, run, analyze (planned)
notebooks/              # Kaggle/Colab thin execution notebooks calling shared code (planned)
manifests/              # public README; private Git-ignored manifests (none frozen)
results/                # public audit/EDA/linkage aggregates (T01); predictions/figures (planned)
demo/                   # live minimal UI/CLI (planned)
Makefile
requirements.lock
```
Do not commit raw data, secrets, raw outputs or model files. `ELLIPSE-Corpus/`, `*.csv`, `results/private/`, `results/raw/` and `manifests/private/` are Git-ignored. Notebooks must share the same code/config, not duplicate experimental logic.

## Resource/time priorities
Time budget in the brief is approximately 20–25 hours over one week. Remaining deadline is 22 Dec, 23:59 Cairo. Prioritize a complete, interpretable paired primary experiment and live demo rather than maximizing model count. Experimental model execution may run unattended within provider limits, while the candidate completes analysis/report code; do not claim feasibility before measured throughput. If necessary, omit optional models, extra diagnostics or primary expansion by pre-test amendment. Never relax held-out separation, the three required arms, evidence output, core analysis, or declaration merely to finish more models.

## Definition of implementation-ready
Initial protocol committed and reviewed; local data access verified; licenses/processing restrictions understood; mock scorer and audit tasks may begin without real model calls. Definition of held-out-ready is stronger: all [freeze gates](11_Final_Freeze_Checklist.md) cleared or scope reduced with documented preregistered amendment.
