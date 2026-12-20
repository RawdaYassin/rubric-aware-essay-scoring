# 10 — Reproducibility, demo and reporting contract

## Reproducibility
Pin Python, dependencies, transformers/torch/accelerate/bitsandbytes, platform/device versions, checkpoint and tokenizer commit hashes, quantization parameters, chat template, seeds, prompt/rubric hashes, sampling/analysis code revisions, input file hashes, manifests, score schema, effective generation configs, timestamps, and retry policy. Record non-deterministic kernels or hosted-model snapshot limits. Archive actual outputs and run metadata (restricted where needed) before computing test metrics. Distinguish reanalysis of frozen outputs from running expensive free-GPU inference; identical generated tokens across hardware/model services are not guaranteed.

Planned commands (to implement and test in later phase):
- `make reproduce`: one command loads frozen privacy-safe predictions and permitted gold data (or fetches/verifies corpus locally per documented license), verifies manifest/hash/config, fits baselines with development-only data, recomputes metrics/CIs/tests/tables/figures and writes results into deterministic paths. Fail closed if data/predictions missing; never fabricate example results. Include evidence-audit annotations if permitted in aggregate or sanitized form, otherwise private input setup for authorized reproduction.
- `make experiment`: reruns full frozen scoring workflow from checkpoint config on appropriate GPU/carrier with manual credentials/user-approved data access; checkpoints and supports resume. Runtime and hardware stated.
- `make demo`: launches a CLI or Streamlit UI that accepts a new essay and optional writing prompt, selects a supported model and condition, validates six scores with confidence and evidence, visibly labels any failure. Demo inference calls same scorer as experiment, not cached responses for candidate-provided new input.

If sharing full predictions containing PII-sensitive content is not permitted, store safe numerical results separately and document how authorized users access/produce any restricted input. Report any reproduction limitation transparently; do not make a one-command claim until tested. Public code/aggregates should retain no essay raw text or credentials.

## Interview plan (30 minutes)
15 minutes slides, 5 minutes new essay live demo, 10 minutes questions. Prepare a primary live path via available Kaggle/Colab GPU/remote endpoint with original experimental model revision/settings when feasible; validate access, cold-start, generation speed and schema before interview. Optional local Ollama qwen2.5:1.5b-instruct fallback uses same prompt/schema and is prominently labeled a different model, not a replacement for primary evidence. Verify local compatibility and runtime first. Include no cached score as if live. Practice novel ordinary and modified essays; the challenge may supply altered examples. Do not add adversarial condition to confirmatory study. Flag confidence as model-reported, quotes as exact match or not, not validated educational decisions.

## Report outline (≤6 pages including required material, check actual pagination)
1. Question, scoped gap, hypotheses and contribution.
2. Dataset/split, models and compute, prompt conditions, rubric and scoring, sample design.
3. Statistical approach, baseline and human reference.
4. Main results with effect sizes, significance, CIs and coverage (compact figure/table).
5. Error and evidence analysis, reliability/repeats and illustrative safe examples.
6. Limitations, interpretation, next experiment, references/compact disclosures as space permits.

## Slides outline (≤10 slides)
1. Question and motivation
2. Literature gap and hypotheses
3. Dataset and rubric
4. Paired experimental design
5. Models, scoring and compute
6. Primary results
7. Criterion/model and baseline/human comparisons
8. Errors and evidence
9. Limitations and next experiment
10. Conclusion and live demo handoff

No results placeholders in submitted PDF masquerading as completed data. Include only actual completed models and runs. Final report should describe any failed/incomplete scheduled models and consequences. Keep PDF slide/report page counts verified.

## Final handover
Repository URL with preserved registration history, technical report PDF, slides PDF, declaration of AI tools (separate). Cite any reused method or code, ensure ability to explain every line. Work-alone requirement allows AI assistants with disclosure; do not recruit collaborators.
