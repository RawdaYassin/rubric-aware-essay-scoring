# Results layout

Only privacy-safe aggregates and figures are committed here:

- `results/audit/` — public data quality and leakage audit summary/report.
- `results/eda/` — descriptive tables, figures and report.
- `results/linkage/` — public aggregate human-rater linkage and privacy audit.
- `results/rubric/` — public non-sensitive rubric extraction provenance and
  condition integrity report (hashes/counts/structure/mapping only; no
  descriptor text).
- `results/benchmark/` — privacy-safe public T04/T04R aggregate feasibility reports.
  `T04_feasibility_pending.*` remains explicitly marked pending cloud GPU
  execution for the four-model T04 plan and contains no measured numbers. Real
  cloud runs may add only privacy-safe aggregate JSON/Markdown/CSV under a
  run/model directory after verified consolidation; no raw responses, prompts,
  essays or tokens.
- `results/benchmark/qwen3-8b-targeted/` — supplied actual T04R targeted
  `Qwen/Qwen3-8B` synthetic-only screen outputs (`targeted_original.json`,
  `targeted_explicit_json_v2.json`) and `comparison_report.md`. The original
  prompt failed structural validation; `explicit_json_v2` passed short-gate and
  batch profiles with schema/evidence/eligibility valid for `full`, `names` and
  `shuffled` on one Tesla T4 (batch size 1 recommended). The screen used
  synthetic placeholder data only, computed no quality metrics and did not
  measure two-replica execution.
- `results/experiment/` — privacy-safe public aggregate experiment artifacts only:
  preliminary held-out eligibility counts (`heldout_eligibility_preliminary.json`),
  development-only precision simulation outputs, development pilot report and
  packet provenance (`development_pilot_report.json`,
  `development_packet_provenance.json`), and final frozen test packet provenance
  (`test_packet_provenance.json`), plus T07 final statistical analysis of the
  sealed 300-essay Kaggle operational fallback (`main_execution_report.json`,
  `final_analysis.json`, `final_error_analysis.json`,
  `T07_statistical_results_summary.md`, `T07_hypothesis_conclusions.md`,
  `T07_human_reliability.md`, `T07_error_analysis.md`,
  `T07_verification_report.md`, 11 Markdown tables in `tables/` and 7 figures in
  `figures/`). T07 public outputs contain only aggregate counts/estimates,
  confusion matrices, development-derived prompt-topic names, hashes and model
  identifiers; qualitative manual evidence review is explicitly unavailable and
  human-linked reliability uses only n=9 verified rows with documented
  instability. Essay IDs, candidate lists, worker
  bundles, packets, predictions, gold labels, manifests, human-reference rows,
  authorization and freeze receipt remain Git-ignored under `results/private/`.
  The frozen transfer archive `T06_Frozen_Test_Packet.zip` is private/local and
  contains exactly `scorer_packet.json`, `experiment_authorization.json` and
  `final_freeze_receipt.json`.
- `results/private/` — Git-ignored restricted local/cloud-runtime outputs:
  per-record audit ledgers/quarantine flags, descriptor-bearing canonical
  rubric/condition JSON, T03 result stores and T04 private benchmark state,
  staged raw model responses and inflight/recovery markers. Never commit raw
  essays, descriptor text, linked privacy flags, private manifests, raw model
  output, model weights or tokens. Private T04 worker stores live under
  `results/private/benchmark/`.

T01/T02 results contain no model predictions or held-out outcomes. The T04
four-model cloud GPU benchmark remains pending; the supplied T04R targeted
Qwen3-8B synthetic screen is integrated under
`results/benchmark/qwen3-8b-targeted/` with no student essays or quality metrics
(QWK/MAE/accuracy) computed. T07 final results under `results/experiment/` are
aggregates from the sealed held-out 300-essay Kaggle fallback executed
externally; no essay text, IDs, gold labels, raw responses or private files are
included, and no inference was rerun in this repository.
