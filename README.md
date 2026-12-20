# Rubric-aware automated essay scoring
**Candidate:** Rawda Yassin Ali | **Challenge:** CIS-AI-MER-01, Nile University | **Protocol date:** 20 December 2026 (Cairo)

**Status: initial pre-experiment protocol. No model scoring, pilot, power simulation or held-out evaluation has been executed by this documentation task.** Dataset audit findings are descriptive checks, not model results. This is the research planning repository, not a completed submission. See the final-freeze checklist before any held-out scoring.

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
| [Protocol configuration](config/protocol.initial.json) | Machine-readable draft; not an executable scoring config |

## Data and licenses
Obtain ELLIPSE from https://github.com/scrosseye/ELLIPSE-Corpus. Use the official development and test partitions. The supplied challenge and dataset README state different CC licenses; clarify before redistribution. Keep the source data, raw outputs, verbatim essay quotes, sensitive fields, and private credentials outside the public repository. The full eight-paper literature review and original rubric DOCX are separate supplied references, not redistributed in this package.

## Starting work
The package is prepared with a local initial documentation commit. Inspect that commit and the documents, then preserve its history when moving to your own Git repository. No remote has been configured or pushed. The initial commit precedes all future model experiments in this workflow; the candidate must ensure no earlier scoring has occurred and record the actual timeline. Review and commit amendments before using test results. Do not rewrite history to imply earlier registration.

The intended commands `make reproduce`, `make experiment`, `make demo` are **planned interfaces**, not implemented. No dependency installation, model loading or inference has been performed.

## Submission deadline
Tuesday 22 December 2026, 23:59 Cairo. Submit repository link, technical report PDF (≤6 pages), slides PDF (≤10 slides), and an AI tools declaration. The interview includes 15 minutes presentation, 5 minutes live demo, 10 minutes questions.
