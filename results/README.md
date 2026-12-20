# Results layout

Only privacy-safe aggregates and figures are committed here:

- `results/audit/` — public data quality and leakage audit summary/report.
- `results/eda/` — descriptive tables, figures and report.
- `results/linkage/` — public aggregate human-rater linkage and privacy audit.
- `results/rubric/` — public non-sensitive rubric extraction provenance and
  condition integrity report (hashes/counts/structure/mapping only; no
  descriptor text).
- `results/private/` — Git-ignored restricted local outputs: per-record audit
  ledgers/quarantine flags and descriptor-bearing canonical rubric/condition
  JSON. Never commit raw essays, descriptor text, linked privacy flags, private
  manifests or private model output.

T01/T02 results contain no model predictions or held-out outcomes.
