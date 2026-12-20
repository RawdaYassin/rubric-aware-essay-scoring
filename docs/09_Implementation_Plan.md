# 09 — Implementation plan and acceptance gates

## Current boundary
This repository contains research planning, verified descriptive CSV audit and initial registration only. No model dependencies, inference functions or experimental results yet. Each next task should be verified independently; avoid claiming tests ran when only specifications exist.

| Sequence | Engineering task | Required acceptance evidence |
|---:|---|---|
| 1 | Data loader/audit and privacy gate | Hashes match source, columns/grid verified, split intact; no labels in scorer input; near-duplicate/eligibility rules and restricted raw data |
| 2 | Canonical rubric JSON + arm generator | Exactly six×five official cells; verify against DOCX; same names/order/grid; all blocks once; no fixed points; prompt/hash diff test; no unauthorized redistribution |
| 3 | Scorer core and result schema | Six analytic scores, confidence, justification and quotes; mock response unit tests incl. invalid grid, missing fields, malformed JSON, hallucinated quote, unicode/newline; separate score/evidence failures |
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
docs/                   # protocol and decision history
config/                 # final model/prompt/analysis settings
src/aes/                # data, rubrics, prompts, scorer, inference, statistics
tests/                  # unit/integration/reproducibility tests
scripts/                # audit, benchmark, freeze, run, analyze
notebooks/              # Kaggle/Colab thin execution notebooks calling shared code
manifests/              # privacy-safe versions/hash records
results/                # permitted predictions/aggregates/figures
demo/                   # live minimal UI/CLI
Makefile
requirements.lock
```
Do not commit raw data, secrets, raw outputs or model files. Notebooks must share the same code/config, not duplicate experimental logic.

## Resource/time priorities
Time budget in the brief is approximately 20–25 hours over one week. Remaining deadline is 22 Dec, 23:59 Cairo. Prioritize a complete, interpretable paired primary experiment and live demo rather than maximizing model count. Experimental model execution may run unattended within provider limits, while the candidate completes analysis/report code; do not claim feasibility before measured throughput. If necessary, omit optional models, extra diagnostics or primary expansion by pre-test amendment. Never relax held-out separation, the three required arms, evidence output, core analysis, or declaration merely to finish more models.

## Definition of implementation-ready
Initial protocol committed and reviewed; local data access verified; licenses/processing restrictions understood; mock scorer and audit tasks may begin without real model calls. Definition of held-out-ready is stronger: all [freeze gates](11_Final_Freeze_Checklist.md) cleared or scope reduced with documented preregistered amendment.
