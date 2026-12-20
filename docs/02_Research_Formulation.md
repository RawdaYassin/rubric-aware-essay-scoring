# 02 — Research formulation

## Working title
Evaluating Rubric Effectiveness and Semantic Alignment in LLM-Based Automated Essay Scoring: A Criterion-Level Study

## Research question (Question 1)
To what extent does the presence and correct semantic alignment of expert-authored rubric descriptors improve zero-shot LLM agreement with human criterion-level essay scores on ELLIPSE?

## Problem in plain language
An LLM may score an essay using general writing-quality knowledge even when an expert rubric is supplied. Knowing that a rubric-aware model scores well does not tell us that the rubric itself contributed to that agreement. If correctly assigned descriptions help and intentionally wrong descriptions degrade agreement, we have behavioral evidence that semantic alignment matters. If correct descriptions do not improve agreement, the added rubric may be redundant for this setup, inadequately implemented, or the experiment may lack precision.

## Approved hypotheses
- **H1 (descriptor usefulness):** On the primary model, correctly aligned full rubric produces higher macro-average six-criterion QWK than criterion names only.
- **H2 (semantic alignment):** On the primary model, correctly aligned full rubric produces higher macro-average six-criterion QWK than shuffled rubric.
- H0 for each directional contrast: improvement is ≤0. The randomization procedure tests exchangeability under the sharp no-condition-effect null (see analysis plan).
- Primary model: Qwen/Qwen3-14B. Primary endpoint: macro QWK, unweighted over all six criteria. MAE is a key secondary endpoint.

No guarantee of effect or significance is assumed. A negative finding is scientifically useful.

## Secondary research aims (exploratory)
Assess whether effects differ among Cohesion, Syntax, Vocabulary, Phraseology, Grammar and Conventions; describe behavior across the selected dense, MoE and different-family models on the common essays; inspect systematic score bias and compression, criterion differentiation, model confidence, authentic supporting evidence, and repeated-run stability.

We do not test training/LoRA, model activation interventions, adversarial attacks, fairness certification, optimized rubric generation, or one-call versus six-call comparisons. Model size, family, architecture, pretraining, instruction tuning and compute are not independently manipulated, so model comparisons are descriptive, not causal architecture effects.

## Interpretation patterns
| Observed pattern | Interpretation to investigate |
|---|---|
| Full exceeds names and shuffled | Aligned rubric prompting appears beneficial under the conditions tested. |
| Full exceeds shuffled but not names | Wrong guidance may harm agreement without demonstrated benefit of full detail. |
| Full exceeds names but not shuffled | Added information may help, but correct mapping has no demonstrated advantage. |
| Differences uncertain/small | No robust improvement demonstrated; inspect confidence intervals, power, failures, overlap and prompt length. |
| Full worse than comparison | Directional hypothesis is challenged; check specific errors, compliance and alternative explanations before interpreting. |

These are behavioral conclusions, not proof that the model understands or follows a rubric internally.
