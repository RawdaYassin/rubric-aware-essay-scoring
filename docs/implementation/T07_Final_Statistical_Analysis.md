# T07 final statistical analysis and reporting

**Status (22 December 2026): T07 final statistical analysis completed on the sealed 300-essay Kaggle operational fallback (`kaggle_fallback_300`).** The frozen 500-essay distributed experiment was executed partially: Kaggle workers 0 and 1 completed 1,200 scheduled requests, while Colab worker 2 was unavailable for the recorded operational reason `Colab GPU quota exhaustion and inability to start a second Kaggle GPU session.` The predesignated nested 300-essay Kaggle fallback was consolidated and analyzed with the unchanged registered analysis code. No inference was rerun, no frozen methodology/rubric/analysis code was altered, and no score-directed fallback or selection occurred. Only privacy-safe aggregates, tables, figures and documentation are committed; private bundle, predictions, packet, gold, human-reference rows and scoring stores remain Git-ignored under `results/private/`.

## 1. Inputs and verification

- Frozen packet: `results/private/experiment/test/18cdaf15c8b01592/scorer_packet.json`, canonical packet SHA-256 `18cdaf15c8b01592318a200791e77b65f46303af481d706620bf893f6dce510a`; manifest SHA-256 `d3fe7d22248db61c1feed46ba191147dbd3b7c334e474c845b5da0faa5f1e010`; configuration SHA-256 `ac912075f187071799cab35ebf8856ee6ec2b3b0217d1dc2ec3cb390a96f8a59`. Packet verification was performed with `AES_PROMPT_VARIANT=explicit_json_v2` without modifying frozen files.
- Private worker bundle: `PRIVATE_kaggle_worker_bundle.zip` (repo root), preserved locally at `results/private/experiment/PRIVATE_kaggle_worker_bundle.zip` and imported via `scripts/transfer_worker_bundle.py import --packet ... --private-root results/private/experiment/distributed --workers 0,1 --zip ...`. Import verified both workers against the frozen packet (`verified_workers: [0,1]`). The bundle contains opaque record keys, scores, confidence, per-criterion exact-evidence flags, schema/auxiliary/eligibility flags, attempt/regeneration/transport counters and failure-code tallies inside integrity envelopes; no essay text, raw responses, quotes or justifications.
- Sealed fallback consolidation: `scripts/consolidate_experiment.py --packet ... --private-root results/private/experiment/distributed --predictions results/private/experiment/distributed/PRIVATE_predictions_300.json --fallback-reason "Colab GPU quota exhaustion and inability to start a second Kaggle GPU session." --report results/experiment/main_execution_report.json`. Consolidation filtered gold to the sealed 300-essay Kaggle fallback keys (subset of frozen packet/gold), producing the expected counts below.
- Human reference: `scripts/create_human_reference.py --gold ... --predictions ... --linkage-ledger results/private/audit/linkage_private_ledger.json --output results/private/experiment/human_reference_PRIVATE.json --confirm-reviewed-linkage` (strict verified-linkage rows only; no raw-rater rows published).
- Registered analysis: `scripts/analyze_experiment.py --gold ... --predictions ... --human-reference results/private/experiment/human_reference_PRIVATE.json --output results/experiment/final_analysis.json` (unchanged frozen implementation; 10,000 bootstrap replicates and 10,000 paired vector permutations, seed 2026/2027 as registered; Holm adjustment over H1/H2).
- Extended quantitative error/evidence analysis: new `scripts/t07_extended_analysis.py` (additive; consumes sealed packet/gold, private consolidated predictions, registered `final_analysis.json`, `main_execution_report.json`, private human reference and development word-count quantiles; verifies packet/gold/human bindings through `_validate_human_reference`, asserts privacy on every public payload and rejects private identifiers). It does not modify `src/aes/experiment/analysis.py` or any frozen scoring/prompt/validation logic. Script SHA-256: `e35d317236d236ccf16f9700d30c72be8b8c1e5b781a155dfc1927bc2419bff4`.
- Final analysis output SHA-256: `results/experiment/final_analysis.json` `487057d9800a85c8f0babb24f86144891f6cd8f1a881da6ff5d4277446581742`; consolidation report SHA-256: `results/experiment/main_execution_report.json` `91bcebc08067c45a9aeec5a5bf283a8ab86feceadbe0f3d871311494521a23c4`; extended public error/evidence analysis SHA-256: `results/experiment/final_error_analysis.json` `e34c81ed70382630656663267266730e4118411b91f793898f26a5d24ee3d118`.

## 2. Verified execution and data-state counts

- 300 unique essays, 1,200 scheduled requests, 1,192 score-eligible responses, 296/300 complete three-condition essays (98.67% coverage), 50 repeated essays on the Kaggle workers (scheduled repeat requests: 50 essays × 2 extra runs × 3 conditions = 300; total 1,200 = 900 run-1 + 300 repeat requests).
- Run 1: full 300/300 eligible (295 schema-compliant, 154 all-six-exact); names 296/300 eligible (291 schema-compliant, 110 all-six-exact); shuffled 300/300 eligible (296 schema-compliant, 144 all-six-exact). Auxiliary-valid including evidence equals all-six exact (154/110/144).
- Ineligible: 8 responses / 4 unique essays, all Names; two repeat essays failed in all three runs (6 rows) and two non-repeat essays failed in run 1 (2 rows). All 1,192 eligible rows have `attempt_count=1`; all 8 ineligible rows have `attempt_count=2`, `regenerations=1`, `transport_retries=0`. Recovered-after-regeneration count is 0; every regenerated request failed after the one allowed identical-prompt regeneration; no transport retries occurred. All failures were Names requests; names coverage 0.9867 passed the 95% gate. Failure-code event tallies: malformed_json 6, output_truncated 6, truncated_response 6, invalid_criterion_keys 10, missing_score 4, missing_confidence 2, missing_quotes 2, missing_justification 8, quote_not_exact 2,233 (20 on ineligible rows; 2,213 auxiliary events on eligible rows), invalid_quotes 23 (all on eligible rows, auxiliary only).
- Evidence/confidence: all 1,192 eligible rows have six confidence values (range 0.70–0.95; names up to 0.90) and six `evidence_exact` booleans; 5,342/7,152 eligible criterion cells exact across all rows/runs; run-1 criterion exact counts full 1,403/1,800, names 1,295/1,776, shuffled 1,376/1,800; all-six-exact run 1 full 154, names 110, shuffled 144. Run-1 exact counts and schema/auxiliary separation are in `results/experiment/tables/t07_exact_quote_validation.md`.
- Binding checks: 500 packet records, 50 repeat keys, 300 fallback keys; prediction keys are a subset of fallback keys; `essay_words` in gold equals whitespace word counts of packet text for all 500; human-reference packet SHA matched; strict linked subset 14/500 frozen and 9/300 fallback. Development word-count quantiles q25=294, q50=402, q75=526.5 (fallback gold word counts min 46, max 1,193).
- Report field note: `main_execution_report.json` records `"pilot_score_gate_passed": false` because the runner only auto-sets that flag for development-scope execution; the development pilot report itself passed its score gate and is unchanged (see the 21 December 2026 final freeze amendment). This field does not indicate a new gate failure or alter the fallback analysis.

## 3. Registered confirmatory results

Full details and CIs are in `results/experiment/T07_statistical_results_summary.md`, `results/experiment/final_analysis.json`, and the Markdown tables under `results/experiment/tables/`:

| Condition | n | Macro QWK [95% CI] | Macro MAE [95% CI] |
| --- | --- | --- | --- |
| full | 300 | 0.1819 [0.1414, 0.2248] | 0.8356 [0.7919, 0.8789] |
| names | 296 | 0.0912 [0.0646, 0.1200] | 1.0507 [0.9992, 1.1033] |
| shuffled | 300 | 0.2087 [0.1667, 0.2518] | 0.7953 [0.7533, 0.8383] |

- **H1 (descriptor usefulness, full vs names, paired n=296):** ΔQWK +0.08983, nominal 95% CI [0.05688, 0.12173], one-sided permutation p = 9.999e-05, Holm p = 0.00020; ΔMAE +0.21199 [0.18497, 0.23986]. Coverage gate passed (0.9867); `hypothesis_supported=true`. Supported under the registered directional test/Holm rule; the nominal CI lower bound exceeds the prespecified +0.05 practical threshold (a compatibility/precision statement, not proof the true effect exceeds 0.05).
- **H2 (semantic alignment, full vs shuffled, paired n=300):** ΔQWK −0.02678, nominal 95% CI [−0.04922, −0.00478], one-sided p = 0.99020, Holm p = 0.99020; ΔMAE −0.04028 [−0.06000, −0.02028]. Coverage gate passed (1.0); `hypothesis_supported=false`. The point estimate and nominal CI lie wholly below zero, contradicting the hypothesized positive direction; report as not supported/negative direction, with no equivalence or "no effect" claim.
- **Mean baseline (constant development mean):** macro QWK ≈ 0 (CI [0, 0]), macro MAE 0.4972 [0.4647, 0.5311]. All three conditions exceed baseline QWK but have higher MAE than baseline (baseline−condition ΔMAE full −0.3383, names −0.5504, shuffled −0.2981), driven by systematic under-scoring/compressed predicted ranges.
- **Repeated-run consistency (n=50/48/50 full/names/shuffled):** run1 vs run2 and run1 vs run3 macro QWK 1.0 and MAE 0.0; all eligible repeat pairs identical six-score vectors across all three runs; schema/evidence compliance stable within run; only the same two Names essays ineligible in all three runs.
- **Human reference (strict verified linkage, n=9/300 fallback, 14/500 frozen):** human-human macro QWK 0.0499 [−0.1782, 0.2935], macro MAE 0.5000 [0.2963, 0.7407]; 394/10,000 macro-QWK bootstrap replicates undefined, flagged unstable (>1%), Phraseology also unstable (266/10,000 undefined). Contextual model-vs-individual-rater point estimates (descriptive, no formal test) and published Cohen's kappa contextual references are in `results/experiment/tables/t07_human_reliability.md`. Not a ceiling; do not generalize from n=9.

## 4. Extended error/evidence outputs

`scripts/t07_extended_analysis.py` writes:

- `results/experiment/final_error_analysis.json` (public aggregate; includes execution/attempt summaries, hypotheses, baseline comparison, error by criterion/gold level/essay, confidence analysis, exact-quote validation, repeat consistency, human reliability linkage context, limitations and artifact index).
- `results/experiment/tables/` (11 Markdown tables): `t07_execution_summary.md`, `t07_primary_contrasts.md`, `t07_condition_metrics.md`, `t07_baseline_comparison.md`, `t07_error_by_criterion.md`, `t07_error_by_score_level.md`, `t07_error_by_essay.md`, `t07_confidence_analysis.md`, `t07_exact_quote_validation.md`, `t07_repeat_consistency.md`, `t07_human_reliability.md`.
- `results/experiment/figures/` (7 PNGs): `t07_primary_contrasts.png`, `t07_condition_metrics.png`, `t07_confusion_matrices.png`, `t07_error_level_and_magnitude.png`, `t07_confidence_and_evidence.png`, `t07_essay_error_distribution.png`, `t07_repeat_consistency.png`.
- Narrative results: `results/experiment/T07_statistical_results_summary.md`, `results/experiment/T07_hypothesis_conclusions.md`, `results/experiment/T07_human_reliability.md` and `results/experiment/T07_error_analysis.md`.
- Verification record: `results/experiment/T07_verification_report.md` (inputs, artifact hashes, deterministic reproduction, tests, privacy scan, limitations and commit hashes).

Key quantitative patterns: pervasive negative signed error/central compression (predicted SD 0.21–0.49 vs gold 0.60–0.68); severe under-scoring at high gold levels (gold 5.0 signed error −1.90 full, −2.60 names, −2.05 shuffled); high-confidence severe errors 79/1,794 full, 189/1,639 names, 80/1,761 shuffled, with exploratory ECE 0.428/0.522/0.366 and only weak confidence–|error| association; exact-quote status not consistently associated with lower error; qualitative manual review unavailable because raw quotes/justifications/T03 stores were not exported before session expiry (explicitly marked `not_available`, zero rows, nothing fabricated). Optional docs/08 discrimination diagnostics (EIC, CMD, cross-criterion QWK/CAG, descriptor-following) were intentionally not computed in reduced scope.

## 5. Reproduction

Run from the repository root with the existing `.venv` (Python 3.14 environment used for all tests). The private paths are local-only and must never be committed:

```bash
export PYTHONPATH=src
export AES_PROMPT_VARIANT=explicit_json_v2
PY=.venv/bin/python
P=results/private/experiment
PACKET="$P/test/18cdaf15c8b01592/scorer_packet.json"
GOLD="$P/test/18cdaf15c8b01592/gold_LOCAL_ONLY.json"
PRED="$P/distributed/PRIVATE_predictions_300.json"

# 1. Re-verify/import bundle (if beginning from the preserved local archive)
$PY scripts/transfer_worker_bundle.py import --packet "$PACKET" \
  --private-root "$P/distributed" --workers 0,1 \
  --zip "$P/PRIVATE_kaggle_worker_bundle.zip"

# 2. Consolidate predesignated Kaggle fallback with exact recorded reason
$PY scripts/consolidate_experiment.py --packet "$PACKET" \
  --private-root "$P/distributed" --predictions "$PRED" \
  --fallback-reason "Colab GPU quota exhaustion and inability to start a second Kaggle GPU session." \
  --report results/experiment/main_execution_report.json

# 3. Human reference and unchanged registered analysis
$PY scripts/create_human_reference.py --gold "$GOLD" --predictions "$PRED" \
  --linkage-ledger results/private/audit/linkage_private_ledger.json \
  --output "$P/human_reference_PRIVATE.json" --confirm-reviewed-linkage
$PY scripts/analyze_experiment.py --gold "$GOLD" --predictions "$PRED" \
  --human-reference "$P/human_reference_PRIVATE.json" \
  --output results/experiment/final_analysis.json

# 4. Extended aggregate diagnostics/tables/figures
$PY scripts/t07_extended_analysis.py \
  --packet "$PACKET" --gold "$GOLD" --predictions "$PRED" \
  --final-analysis results/experiment/final_analysis.json \
  --execution-report results/experiment/main_execution_report.json \
  --human-reference "$P/human_reference_PRIVATE.json" \
  --output results/experiment/final_error_analysis.json \
  --tables-dir results/experiment/tables --figures-dir results/experiment/figures
```

All random seeds are frozen in the registered analysis; re-running `analyze_experiment.py` and `t07_extended_analysis.py` reproduces the public aggregates deterministically (figures may differ only in PNG metadata if library versions change; in this environment all 19 extended outputs, including PNGs, reproduced byte-identically). The extended script's public-output guards assert no private keys/identifiers appear in any generated JSON/Markdown/table payload, and the separate verification scan checks all public T07 outputs including figures.

## 6. Validation, privacy and limitations

- Non-integration test suite: `make test` / `PYTHONPATH=src .venv/bin/pytest -m "not integration" -q` => **253 passed, 8 deselected** (rerun on 22 December 2026 after final script/output/doc changes; includes 30 new synthetic helpers/privacy/human-validation tests in `tests/test_t07_extended_analysis.py`). The 8 local-corpus integration tests were not rerun to avoid opening held-out corpus text; their prior documented result remains 8 passed and no integration code changed. New analysis script is additive and not imported by training/scoring code; no model/scorer/inference code was modified.
- Determinism: after the final script edit, rerunning `scripts/t07_extended_analysis.py` reproduced all 19 public outputs (JSON, 11 tables and 7 figures) byte-identically; `analyze_experiment.py` and bundle import/consolidation previously reproduced their outputs byte-identically.
- Privacy: public `results/experiment/` outputs contain only aggregate counts/estimates, confusion matrices, development-derived prompt-topic names, hashes and model identifiers. Scripts enforce central `assert_public_payload_safe` plus T07-specific exclusions (record_key, request_id, essay_id, essay_text, writing_prompt, text, prompt, quotes, justifications, rater scores, etc.) and explicit private-identifier substring checks. A post-generation scan of all public T07 JSON/Markdown/table/figure outputs and PNG metadata against actual private record keys, request IDs, essay IDs and essay-text fragments found zero matches (details in `results/experiment/T07_verification_report.md`). Private bundle/predictions/gold/manifests/human-reference/scoring stores remain under Git-ignored `results/private/` and are not staged.
- Limitations to carry into the technical report: 300-essay Kaggle fallback rather than frozen 500 (reduced precision/power); H1 nominal CI lower bound just above +0.05; H2 negative direction and no equivalence claim; Names-only failures (4 unique essays, 8 rows; coverage 98.67% passed); severe central compression/under-scoring and lower-than-baseline MAE; high-confidence severe errors; exact-quote status not implying relevance/support; qualitative manual evidence review unavailable; human reference n=9 with unstable macro QWK bootstrap; single model and single execution; optional docs/08 discrimination diagnostics not computed; no classroom deployment claim.
