# Rubric-aware automated essay scoring
**Candidate:** Rawda Yassin Ali | **Challenge:** CIS-AI-MER-01, Nile University | **Protocol date:** 20 December 2026 (Cairo)

**Status: initial pre-experiment protocol with T01 data infrastructure, T02 rubric extraction/prompt generation and T03 deterministic scorer core/result schema implemented and validated (21 December 2026). No model scoring, inference, pilot, power simulation or held-out evaluation has been executed, and no held-out sample has been selected or frozen.** Dataset audit findings are descriptive checks, not model results. This is the research planning repository, not a completed submission. See the final-freeze checklist before any held-out scoring.

## Research objective
Evaluate whether correctly aligned expert rubric descriptors improve zero-shot criterion-level scoring against human ratings on ELLIPSE. Compare full rubric, criterion names only, and semantically shuffled rubric on identical held-out essays within each model.

## Read in order
| File | Purpose |
|---|---|
| [01 Literature Review](docs/01_Literature_Review.md) | Synthesis of eight reviewed papers and bounded research gap |
| [02 Research Formulation](docs/02_Research_Formulation.md) | Title, question, hypotheses, scope |
| [03 Pre-Registration](docs/03_Pre_Registration.md) | Initial confirmatory commitments, decision rules and gates |
| [04 Dataset Audit and EDA](docs/04_Dataset_Audit_and_EDA.md) | Verified file audit, leakage and reliability protocol |
| [05 Experimental Design](docs/05_Experimental_Design.md) | Paired sample, models, conditions, feasibility and repeats |
| [06 Scorer Technical Specification](docs/06_Scorer_Technical_Specification.md) | Rubric, prompt, output and failure contract |
| [07 Statistical Analysis Plan](docs/07_Statistical_Analysis_Plan.md) | QWK, MAE, CIs, tests, effect sizes and IRR |
| [08 Error Analysis Protocol](docs/08_Error_Analysis_Protocol.md) | Diagnostic and evidence-validity plans |
| [09 Implementation Plan](docs/09_Implementation_Plan.md) | Ordered engineering tasks and acceptance gates |
| [10 Reproducibility and Demo](docs/10_Reproducibility_and_Demo.md) | Reproduction contract and live interview plan |
| [11 Freeze Checklist](docs/11_Final_Freeze_Checklist.md) | Items remaining before test scoring |
| [AI Declaration](docs/AI_Tools_Declaration.md) | Living disclosure, to be finalized before submission |
| [Amendments](docs/Protocol_Amendments.md) | Transparent deviations and feasibility decisions |
| [T01 Data Infrastructure](docs/implementation/T01_Data_Infrastructure.md) | Implemented loader, audit/EDA/linkage outputs, sampling utilities, tests and reproduction record |
| [T02 Rubric and Prompt Generation](docs/implementation/T02_Rubric_and_Prompt_Generation.md) | Official rubric extraction, controlled conditions, shared response contract, prompt builder, hashes, tests and hardening |
| [T03 Scorer Core](docs/implementation/T03_Scorer_Core.md) | Verified scoring configuration identity, deterministic response parsing/validation, result schema, failure/evidence separation, retry/selection policy and regression corrections |
| [Protocol configuration](config/protocol.initial.json) | Machine-readable draft; not an executable scoring config |

## Data and licenses
Obtain ELLIPSE from https://github.com/scrosseye/ELLIPSE-Corpus. Use the official development and test partitions. The supplied challenge and dataset README state different CC licenses; clarify before redistribution. Keep the source data, raw outputs, verbatim essay quotes, sensitive fields, and private credentials outside the public repository. The full eight-paper literature review and original rubric DOCX are separate supplied references, not redistributed in this package.

## Starting work
The package is prepared with a local initial documentation commit. Inspect that commit and the documents, then preserve its history when moving to your own Git repository. No remote has been configured or pushed. The initial commit precedes all future model experiments in this workflow; the candidate must ensure no earlier scoring has occurred and record the actual timeline. Review and commit amendments before using test results. Do not rewrite history to imply earlier registration.

T01 data infrastructure is implemented and tested: `make validate-data`, `make audit`, `make eda`, `make linkage`, `make data-pipeline`, `make test` (synthetic unit tests) and `make test-integration` (local ELLIPSE corpus). Public aggregate outputs are under `results/audit`, `results/eda` and `results/linkage`; restricted local ledgers stay in Git-ignored `results/private/`. No held-out manifest exists. See [T01 Data Infrastructure](docs/implementation/T01_Data_Infrastructure.md) for verified findings, decisions and limitations.

T02 rubric extraction and prompt/condition infrastructure is implemented and tested: `make rubric` verifies the official DOCX against its documented SHA-256, extracts the 30 analytic descriptors and generates the deterministic full/names/shuffled conditions with integrity checks. Public non-sensitive hashes/counts/provenance are under `results/rubric/`; descriptor-bearing canonical JSON and condition payloads stay in Git-ignored `results/private/rubric/`. Prompt templates, shared response contract and builder are covered by synthetic unit and local-corpus integration tests. Mandatory T02 corrections now bind each condition to its verified payload SHA-256, reject condition substitution/modified descriptors before scoring, validate resolved public output paths against raw/private symlink access, and include rubric/prompt-template/response-contract hashes in scoring configuration identity. T03 implements the deterministic scorer core and result schema with synthetic mock-response tests (invalid grid, missing fields, malformed JSON, hallucinated/transformed quotes, Unicode/newlines, separate score/evidence failures, retry/selection policy). No inference adapter, model call, actual model scoring or model dependencies exist yet. See [T02 Rubric and Prompt Generation](docs/implementation/T02_Rubric_and_Prompt_Generation.md) and [T03 Scorer Core](docs/implementation/T03_Scorer_Core.md) for hashes, controls and limitations.

The intended commands `make reproduce`, `make experiment`, `make demo` are **planned interfaces**, not implemented. Data/plotting/test dependencies are installed in the local `.venv`; no model/inference dependencies were installed, no model was loaded and no LLM inference has been run.

## Submission deadline
Tuesday 22 December 2026, 23:59 Cairo. Submit repository link, technical report PDF (≤6 pages), slides PDF (≤10 slides), and an AI tools declaration. The interview includes 15 minutes presentation, 5 minutes live demo, 10 minutes questions.
