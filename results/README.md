# Results layout

Only privacy-safe aggregates and figures are committed here:

- `results/audit/` — public data quality and leakage audit summary/report.
- `results/eda/` — descriptive tables, figures and report.
- `results/linkage/` — public aggregate human-rater linkage and privacy audit.
- `results/rubric/` — public non-sensitive rubric extraction provenance and
  condition integrity report (hashes/counts/structure/mapping only; no
  descriptor text).
- `results/benchmark/` — privacy-safe public T04 aggregate feasibility reports.
  `T04_feasibility_pending.*` is explicitly marked pending cloud GPU execution
  and contains no measured numbers. Real cloud runs may add only
  privacy-safe aggregate JSON/Markdown/CSV under a run/model directory after
  verified consolidation; no raw responses, prompts, essays or tokens.
- `results/private/` — Git-ignored restricted local/cloud-runtime outputs:
  per-record audit ledgers/quarantine flags, descriptor-bearing canonical
  rubric/condition JSON, T03 result stores and T04 private benchmark state,
  staged raw model responses and inflight/recovery markers. Never commit raw
  essays, descriptor text, linked privacy flags, private manifests, raw model
  output, model weights or tokens. Private T04 worker stores live under
  `results/private/benchmark/`.

T01/T02 results contain no model predictions or held-out outcomes. T04 cloud
GPU feasibility measurements are pending; no student essays or quality metrics
(QWK/MAE/accuracy) are used in synthetic benchmark reports.
