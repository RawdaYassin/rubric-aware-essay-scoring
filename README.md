# Does rubric-aware prompting improve essay scoring?

Rawda Yassin Ali — Nile University CIS, AI Research Assistant take-home challenge.

A paired evaluation of Qwen3-8B on six ELLIPSE writing criteria. We compared the original expert rubric (Full), criterion names alone (Names), and the same descriptor blocks assigned to incorrect criteria (Shuffled). All conditions scored the same essays.

## Results at a glance

| Condition | Eligible essays (run 1) | Macro QWK ↑ | Macro MAE ↓ |
|---|---:|---:|---:|
| Full | 300 | 0.1819 | 0.8356 |
| Names | 296 | 0.0912 | 1.0507 |
| Shuffled | 300 | 0.2087 | 0.7953 |

Full outperformed Names (paired ΔQWK +0.0898, Holm p = 0.00020), but did not outperform Shuffled (ΔQWK −0.0268, directional Holm p = 0.99020). The development-mean baseline had lower absolute error (MAE 0.4972). These are bounded findings, not a claim of reliable classroom grading. See [results](results/README.md) and [protocol](docs/Research_Protocol.md).

## Project structure

| File | Purpose |
|---|---|
| `rubric.py` | Extract official rubric JSON locally; generate Full, Names, Shuffled. |
| `scorer.py` | Frozen prompt, Qwen inference, score/confidence/quote validation; live demo. |
| `experiment.py` | Short reference implementation of the frozen worker schedule, for a separate new run. |
| `analyze.py` | Registered QWK, MAE, paired bootstrap, permutation test, Holm correction, mean baseline, repeats and human reference; restores original predictions if needed. |
| `reproduce_all.sh` | One-command replay of the exact historical extended analysis from Git. |
| `config/` | Original registration and final frozen evaluation configuration. |
| `docs/` | Literature synthesis, original registration, final protocol and AI disclosure. |
| `results/` | Original aggregate JSON, provenance, figures and concise interpretation. |

No package scaffold, Makefile, development tests, or redundant dependency files. This is a **post-experiment cleanup**, not the code revision used during the completed GPU experiment. The actual inference implementation and full original analysis are preserved in Git history. No scores, hypotheses, or original results were changed.

## Reproduce the completed analysis (CPU only)

Use the existing local virtual environment (the original analysis used Python 3.14.4), and retain your ignored private files in their original locations:

    results/private/experiment/
      test/18cdaf15c8b01592/scorer_packet.json
      test/18cdaf15c8b01592/gold_LOCAL_ONLY.json
      distributed/PRIVATE_predictions_300.json
      human_reference_PRIVATE.json
      PRIVATE_kaggle_worker_bundle.zip

If recreating the original CPU environment, install the single requirements file with Python 3.14:

```bash
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

For the main analysis:

```bash
.venv/bin/python analyze.py
```

This verifies the sealed input file hashes and checks the recomputed aggregate against the original final analysis. If the consolidated predictions file is absent, it restores the exact original predictions in memory from the verified Kaggle worker bundle. Optional file-path and output arguments are available with `--help`. Output goes to `results/reproduced_analysis.json` by default, not the archived result.

For the complete original extended diagnostics, tables and figures (requires the existing Git history and private consolidated predictions):

```bash
bash reproduce_all.sh
```

This extracts the historical analysis code into a temporary directory and re-executes it with your local sealed inputs. No model inference is required. Outputs are written to `results/reproduced/`; original results remain unchanged. If the private predictions file is missing, retain or restore it from the original local pipeline before full replay.

## Live demo (CUDA GPU)

Use a private Kaggle/Colab T4 or other suitable CUDA runtime, Python 3.12. The laptop's small GPU is not sufficient for the frozen 8B configuration. Install the original inference versions (not the Python 3.14 CPU analysis environment):

```bash
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install transformers==4.57.6 accelerate==1.12.0 bitsandbytes==0.48.2 sentencepiece==0.2.1 protobuf==6.32.1 huggingface-hub==0.36.0 safetensors==0.6.2 tokenizers==0.22.1
```

Obtain the official rubric DOCX from [ELLIPSE Corpus](https://github.com/scrosseye/ELLIPSE-Corpus). Do not add the corpus or descriptor JSON to Git.

```bash
python rubric.py ELLIPSE-Corpus/ELL_Rubrics.docx
python scorer.py --rubric results/private/rubric/canonical_rubric.json \
  --essay demo_essay.txt --writing-prompt "Should schools have gardens? Explain your view." \
  --condition full
```

The CLI returns six scores, confidence estimates, justifications and quotes, with separate score/format/exact-evidence status. Use `--condition names` or `--condition shuffled` to demonstrate the controls. The synthetic example was written specifically for the demo and is not a held-out essay.

**Demo status:** the simplified scorer's prompt and rubric payload match the original hashes and the parser has been checked using synthetic responses; a real GPU demo run in this cleaned version is still needed. The original model was already executed successfully on Kaggle. Quota availability is not guaranteed.

## Original execution and reproducibility

The actual experiment used a frozen 500-essay packet with a predesignated 300-essay Kaggle fallback and 200 assigned to Colab. Colab quota exhaustion prevented its arm from running. Both Kaggle replicas completed their schedules, including the repeat subset. The analysis uses only the prespecified fallback and retains all failures.

- Original final freeze: `a7180197b88191e372ab2a9be494ff41985c7c30`.
- Final original analysis implementation and reports: `f0837b8e40eabb06c1e04effe6e966ef068afd98`.
- Original source for exact historical inference: the above freeze commit and `notebooks/T06_Distributed_Kaggle_Colab.ipynb` in history. Use `git show`, `git archive` or an isolated worktree, not a destructive checkout.

For a separate reference rerun, use `python experiment.py --packet <private-packet> --worker 0 --gpu 0` (worker 1 on GPU 1; worker 2 only on an authorized GPU). This is a simplified runner, not the historically validated checkpoint/orchestration system; fresh inference may differ with environment or interruptions. It writes only under `results/private/reference_rerun/`. Do not mix fresh output with the sealed original observations.

## Data and privacy

ELLIPSE is publicly available, but individual student text, labels tied to IDs, raw ratings, quotes, manifests, authorization files, rubric descriptors and model responses remain local and ignored. Only aggregate results are shared. The original project's dataset licensing discrepancy was documented; this repository does not redistribute corpus files or rubric wording. See the historical registration and protocol for chronology.
