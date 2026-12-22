# Single-model continuation — execution runbook
**Status (22 December 2026): T04R/T05–T07 code and synthetic/mock tests validated locally; supplied actual T04R Qwen3-8B synthetic feasibility results integrated; development pilot completed, integrated and reviewed (60/60 score-eligible, 20/20 complete three-arm coverage, 59/60 schema-compliant, 0 regenerations/transport retries, ~29 min max recorded worker duration; evidence-validation limitation: only 32/60 run-1 responses had all six exact evidence quotes and no quality metrics were computed); revised 2,518-record `main_scoring` eligible pool locally reviewed; T06 distributed final freeze completed with the approved 500-essay Kaggle×2 + Colab configuration (150/150/200 unique essays, 25/25/0 repeats, 600 requests per GPU, 1,800 total, predesignated 300-essay Kaggle fallback), private Kaggle+Colab authorization and frozen packet `T06_Frozen_Test_Packet.zip`; T07 final statistical analysis completed on the sealed 300-essay Kaggle operational fallback after Colab was unavailable for the recorded operational reason `Colab GPU quota exhaustion and inability to start a second Kaggle GPU session.` (see [T07 Final Statistical Analysis](T07_Final_Statistical_Analysis.md)). No inference was rerun for T07; only privacy-safe held-out aggregates are committed and gold, manifests, predictions and IDs remain local.**

## 1. Integration status and local validation
The supplied `T05_Single_Model_Experiment_Integration.zip` contents match the repository working tree for tracked code, scripts, tests, notebooks, docs and configs (no tracked differences), so T05 is integrated. Initial preregistration and `config/protocol.initial.json` are unchanged (`c0c62469c6a08d66d190cf386809add8cb3848260b685ed85951709ff60ecdfa`). Never replace `.git`, existing corpus, private data or virtualenv. Validation run on 21 December 2026:
```bash
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -p test_single_model_experiment.py -v
make test
```
The supplied `T06_Distributed_Integration_Patch.zip` is integrated as additive/updated code, scripts, the T06 notebook and [T06 Distributed Execution](T06_Distributed_Execution.md), with the dated distributed amendment recorded in [Protocol Amendments](../Protocol_Amendments.md). Its approved configuration is machine-readable in `config/main_evaluation.distributed.json`; the earlier `config/main_evaluation.candidate.json` remains unchanged for provenance.

Validation run on 21 December 2026:
```bash
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -p test_single_model_experiment.py -v
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -p test_three_replica_plan.py -v
make test
```
Results: 4 T05 single-model synthetic tests and the new T06 3-replica schedule/consolidation/fallback synthetic test passed; full non-integration suite **223 passed, 8 deselected**. `make test-integration` was not rerun in this preparation pass because its shared fixture opens both local splits, including held-out text; the existing 8-test integration suite is unchanged and its prior documented result remains 8 passed. No final test manifest or held-out predictions exist. Review the amendment; commit code and aggregate historical benchmark only, no private files or final authorization. No historical commit rewrites, no push until candidate decides.

## 2. T04R synthetic screen — completed and integrated
The supplied actual screen outputs are preserved under `results/benchmark/qwen3-8b-targeted/`: `targeted_original.json`, `targeted_explicit_json_v2.json` and `comparison_report.md`. The screen used synthetic placeholder essays/rubrics only, no student essays, no retries, no quality metrics and no held-out authorization. Verified identity: `Qwen/Qwen3-8B`, revision `b968826d9c46dd6066d109eabc6255188de91218`, runtime configuration SHA-256 `81f27cd0895acb1c43bf1ff7c24edf422a409aa90320dbd17ee74121079b6bf3`, NF4 weights, FP16 compute, `sdpa`, `enable_thinking=false`.

- **Original prompt:** all three short-gate conditions (`full`, `names`, `shuffled`) returned backend success but failed structural validation with `invalid_top_level_keys` and `missing_criteria`; 0/3 score-eligible and no long-workload/batch profile was measured.
- **`explicit_json_v2`:** short gate 3/3 eligible; `batch1_combined` 6/6 and `batch2` 6/6 eligible with schema, exact evidence and auxiliary fields valid for every case. Batch size 1 is selected (1.2903 vs 1.0953 usable requests/min single GPU for batch 2).
- **Execution caveat:** measured on 1× Tesla T4 (`gpu_count=1`). Two independent GPU replicas is the planned T05 configuration (`workers=2`), not a measured screen result. Do not claim dual-GPU throughput. See `comparison_report.md` for the full condition-level table and decision verification.

If a future screen is rerun, use `notebooks/kaggle_targeted_qwen8b.ipynb` and the pinned code/checkpoint; inspect the actual JSON before selecting. Do not launch real data if no variant passes. Preserve session and cached model. If runtime fails, record the failure; do not replace it silently with a new checkpoint.

## 3. Local development-only pilot preparation (private authorization and packet prepared; review pending)
The source has conflicting license statements; student writing can contain identifying information. The candidate must independently resolve permission for this specific hosted processing, review the 30 source rubric descriptors, and review eligible essays and privacy flags before uploading text. If clearance is absent, do not upload any corpus or packet. Use T01 audit/linkage artifacts locally, never upload them.

**Local artifacts found (21 December 2026):** the local corpus is present under `ELLIPSE-Corpus/`; existing private T01 artifacts are `results/private/audit/linkage_private_ledger.json`, `results/private/audit/near_duplicates_private.json` and `results/private/audit/preliminary_quarantine_ledger.json`. The existing implementation generated a preliminary proposal with **102 unique development IDs** (`preliminary_clean`, no near-duplicate candidates) at Git-ignored `results/private/experiment/dev_eligible_PROPOSAL.json`. This proposal is not an approved eligibility list and does not authorize processing or upload.

Reproduce the preliminary proposal locally (already generated; never commit):
```bash
P=results/private/experiment
mkdir -p "$P"
PYTHONPATH=src .venv/bin/python scripts/propose_eligible_ids.py --scope development \
  --ledger results/private/audit/linkage_private_ledger.json \
  --near-duplicates results/private/audit/near_duplicates_private.json \
  --output "$P/dev_eligible_PROPOSAL.json"
```

Manual candidate review is required before any packet generation: inspect the proposed development records locally, exclude unresolved privacy/licensing/provenance cases, and write the resulting JSON list to `$P/dev_eligible_APPROVED.json`. Only after all gates clear, copy `config/experiment_authorization.template.json` to `$P/experiment_authorization.json` and complete it truthfully for development n=20 (or 20–30). Required development attestation fields include `authorized`, `hosted_processing_approved`, `license_reviewed`, `privacy_eligibility_reviewed` and `rubric_source_reviewed` set to true, plus non-empty `candidate`, `date_cairo`, `review_notes`, `platform="private_kaggle"`, `scope="development"` and `sample_n=20`. This is a candidate attestation, not approval by the code. Such private development authorization, approved list and pilot packet have since been prepared under Git-ignored `results/private/experiment/` and remain unapproved for held-out use; exact IDs, packet, gold and manifest stay private. Pilot execution and score/format/coverage review remain pending.

Use the *measured* successful prompt, batch size and worker count from the integrated screen (`explicit_json_v2`, batch 1, two workers). Run the packet command from the same local environment only after authorization:
```bash
P=results/private/experiment
export AES_PROMPT_VARIANT=explicit_json_v2
SCREEN=results/benchmark/qwen3-8b-targeted/targeted_explicit_json_v2.json
PYTHONPATH=src .venv/bin/python scripts/prepare_experiment_packet.py --scope development \
  --authorization "$P/experiment_authorization.json" \
  --eligible-ids "$P/dev_eligible_APPROVED.json" --screen "$SCREEN" \
  --n 20 --batch-size 1 --workers 2
```
The script validates the authorization and screen before opening either corpus split, prints the private packet directory and writes aggregate public provenance. Inspect selected text locally before any transfer; do not transfer if any gate is unresolved. Only the approved `scorer_packet.json` and exact authorization JSON go to the private hosted environment. Gold, manifest, student IDs, demographics, raw-rater data and source CSVs stay local. If the private upload method itself is not permitted, stop. Attach the T05 code input and private authorized packet to the existing T04R session, add cells from `notebooks/kaggle_experiment_continuation.ipynb`, change input paths, then run. The notebook downloads only the public-safe report by default. Do not publish Kaggle notebook versions containing restricted inputs or outputs. Review score coverage (proposed 95% three-arm complete), quote/format compliance, failures, rate and runtime. Keep exact `explicit_json_v2` identity across pilot and final; do not optimize on held-out data.

## 4. Precision and final freeze
**Approved distributed held-out configuration (2026-12-21, pending development pilot review and final freeze):** `config/main_evaluation.distributed.json` records the approved T06 configuration: 500 unique official eligible held-out essays total; Kaggle GPU 0 = 150 unique essays with 25 repeated; Kaggle GPU 1 = 150 unique essays with 25 repeated; Colab GPU = 200 different essays with no additional repetitions; 600 scheduled scoring requests per GPU (1,800 total); same `Qwen/Qwen3-8B` revision `b968826d9c46dd6066d109eabc6255188de91218`, prompt `explicit_json_v2`, fixed rubric/mapping, seed 42, `max_new_tokens=1024`, no-sampling generation settings and batch size 1; repeat subset 50 drawn only from the nested 300-essay Kaggle subset and stratified 25/25 across Kaggle workers; predesignated 300-essay Kaggle fallback only for recorded operational failure before score inspection. This supersedes the earlier single-platform n=300/two-worker prepared candidate (`config/main_evaluation.candidate.json`, preserved unchanged) for execution planning, but it is not authorization: held-out sampling and execution remain unauthorized until the development pilot passes and is reviewed, precision/sample-size rationale is reviewed, privacy/licensing/hosted-processing is cleared on both platforms, the private reviewed test ID list exists, and separate test authorization plus final freeze are committed. Revised main-scoring eligibility retains privacy/quarantine/near-duplicate exclusions but does not require exact raw-rater text correspondence; the stricter linkage rule remains for human reliability. The preliminary private held-out pool has 2,518 of 2,571 test records (53 privacy-flag quarantines; 0 near-duplicate candidates); public aggregates are only in `results/experiment/heldout_eligibility_preliminary.json`. See [T06 Distributed Execution](T06_Distributed_Execution.md) for the full distributed runbook.

Development-only planning simulation (run separately; may take time):
```bash
PYTHONPATH=src .venv/bin/python scripts/plan_sample_size.py --sizes 300,500 --simulations 100 --replicates 199 \
  --output results/experiment/development_precision_simulation_300_500.json
```
This reduced Monte Carlo planning sensitivity is not measured power. Central assumed baseline .45 QWK and +.05 gain, alternate +.03/+ .10; examine achieved simulation effect, joint Holm rejection and paired CI half-width. Candidate target power .80 and half-width .05; record if attainable n misses targets. Increase simulations if budget permits. Use observed pilot throughput and wall clock: for n test essays and r repeat subset, (3n+6r) scheduled requests before retry overhead; reserve time for analysis/report/slides. Approved distributed plan: n=500, r=50 total = 1,800 requests, split 600 per GPU across Kaggle worker 0, Kaggle worker 1 and Colab worker 2; predesignated operational fallback is the Kaggle 300 = 1,200 requests. Only choose n and r with explicit justification before test sampling; the script will not authorize that choice. Additional repeat runs are retained separately, not averaged.

Once pilot and precision results reviewed and hosted process approved, create test eligibility list from existing linkage/near-duplicate ledgers using `--scope test --rule main_scoring`, manually clear all exclusions, and write the private reviewed list. The prior strict human-reliability linkage rule is separate and must not be used to shrink the main scoring pool:
```bash
P=results/private/experiment
PYTHONPATH=src .venv/bin/python scripts/propose_eligible_ids.py --scope test --rule main_scoring \
  --ledger results/private/audit/linkage_private_ledger.json \
  --near-duplicates results/private/audit/near_duplicates_private.json \
  --output "$P/test_eligible_PROPOSAL.json" \
  --summary-output results/experiment/heldout_eligibility_preliminary.json
```
Complete a separate private test authorization for the distributed plan, including `platform="private_kaggle_colab"`, `sample_n=500`, `repeat_subset_n=50`, `held_out_sampling_authorized=true`, reviewed pilot/precision flags, sample size rationale and genuine hosted-processing attestations. Then (do not run until the development pilot has passed and all gates are cleared):
```bash
PYTHONPATH=src .venv/bin/python scripts/prepare_experiment_packet.py --scope test --authorization "$P/test_authorization/experiment_authorization.json" \
  --eligible-ids "$P/test_eligible_APPROVED.json" --screen "$SCREEN" --pilot-report results/experiment/ACTUAL_PILOT_REPORT.json \
  --n 500 --batch-size 1 --workers 3 --repeat-n 50
```
Use approved actual values: the measured successful screen is `explicit_json_v2` with batch 1; the T06 approved distributed plan uses three workers (two Kaggle GPUs, one Colab GPU), 500 unique essays, 50 repeat essays only on the 300-essay Kaggle subset and a predesignated 300-essay Kaggle fallback for recorded operational failure before score inspection. Do not silently switch to batch 2 merely because it also passed eligibility—the screen measured batch 1 as faster on one T4. Review sampled text; no data transfer without approval. Record exact provenance hashes, batch, runtime and generation, model/prompt, sample n, repeats and candidate decision in dated amendment; commit the freeze. Only after this commit, complete private final_freeze_receipt.json with actual full Git commit, hashes, signed candidate/date and all genuine gates. Original JSON remains unchanged. Then transfer only exact scorer packet, test authorization and freeze receipt privately, not gold or manifest. Run the distributed notebook `notebooks/T06_Distributed_Kaggle_Colab.ipynb` with `PLATFORM=colab` and `PLATFORM=kaggle`; no tuning, no stopping based on accuracy. Consolidate full 500 if all three workers complete, or the predesignated Kaggle 300 fallback only for operationally documented Colab failure before inspecting scores.

## 5. Local analysis, error review, demo
Download sealed prediction file privately, only with clearance, to results/private/experiment; notebook option disabled by default. Never commit or publish it. Use local matching gold:
```bash
python scripts/analyze_experiment.py --gold "$GOLD" --predictions "$PRED" --output results/experiment/final_analysis.json
```
Optional human-human reliability, using verified raw linkage and actual sealed predictions, on a verified subset only:
```bash
python scripts/create_human_reference.py --gold "$GOLD" --predictions "$PRED" \
 --linkage-ledger results/private/audit/linkage_private_ledger.json \
 --output results/private/experiment/human_reference_PRIVATE.json --confirm-reviewed-linkage
python scripts/analyze_experiment.py --gold "$GOLD" --predictions "$PRED" \
 --human-reference results/private/experiment/human_reference_PRIVATE.json --output results/experiment/final_analysis.json
```
Analysis contains per-criterion/macro QWK and MAE, percentile CIs, two one-sided paired vector permutation contrasts with Holm adjustment, effect differences, mean baseline, confusion matrices, gold-level error, paired coverage and failure-aware mean bounds, repeated-run consistency. Human-human QWK/MAE when linked is contextual reference, not a theoretical ceiling. Without linkages no numeric ceiling claimed. Review unstable or low-coverage results; report both hypotheses even if null. No optional supervised baselines are implemented in this reduced scope. Further diagnostics (e.g., confidence calibration, qualitative review) need candidate analysis.
For qualitative evidence support, on authorized private working environment:
```bash
python scripts/export_evidence_review.py --packet "$PACKET" --predictions "$PRED" --private-root "$PRIVATE_ROOT" \
 --output "$PRIVATE_ROOT/evidence_review_PRIVATE.json" --n 10
```
Manually mark supported/partial/unsupported/cannot assess, verify quote is relevant (exact matches alone do not demonstrate support), compare failure/error patterns by criterion and score level; share aggregates or paraphrase without identifiers. No manual support judgments manufactured.

Live demo: use the same cached GPU checkpoint and prompt variant, a fresh synthetic/consented essay, private canonical rubric from make rubric, and run scripts/demo_score.py --rubric PATH --essay PATH --writing-prompt "..." --cache-dir PATH --private-root PATH. Set AES_ALLOW_CLOUD_GPU_INSTALL=cloud-only and AES_PROMPT_VARIANT to the actual frozen choice. Demonstrate live in a prepared GPU session; not validated on local CPU and no free-session guarantee. Avoid real student text in interview.

## 6. T07 final statistical analysis (completed 22 December 2026)

The frozen 500-essay distributed run was only partially executed externally: Kaggle workers 0 and 1 completed their 1,200 scheduled requests; Colab worker 2 was unavailable for the recorded operational fallback reason `Colab GPU quota exhaustion and inability to start a second Kaggle GPU session.` No inference was rerun in this repository. The sealed worker bundle was verified against the frozen packet and imported privately (`verified_workers: [0,1]`), the predesignated nested 300-essay Kaggle fallback was consolidated with the exact operational reason (`results/experiment/main_execution_report.json`; 300 unique essays, 1,200 scheduled, 1,192 score-eligible, 296/300 complete three-condition essays, 50 repeated essays), and the unchanged `scripts/analyze_experiment.py` plus human reference produced `results/experiment/final_analysis.json` (`results/experiment/T07_statistical_results_summary.md`). An additive `scripts/t07_extended_analysis.py` produced `results/experiment/final_error_analysis.json`, 11 aggregate Markdown tables and 7 figures (`results/experiment/T07_error_analysis.md`, `results/experiment/tables/`, `results/experiment/figures/`). Key conclusions: H1 (full vs names) supported (Δ macro QWK +0.0898, nominal 95% CI [0.0569, 0.1217], Holm p=0.00020; nominal CI lower bound exceeds +0.05 threshold); H2 (full vs shuffled) not supported (Δ −0.0268, nominal CI [−0.0492, −0.0048], Holm p=0.99020; direction contradicted, no equivalence claim). All conditions exceed the constant mean baseline on QWK but have higher MAE than baseline; repeat score vectors are identical across all three runs; human-human reference is n=9/300 with unstable macro-QWK bootstrap (394/10,000 undefined); qualitative manual evidence review is unavailable because raw quotes/justifications/T03 stores were not exported before session expiry and nothing was fabricated. Full details, privacy verification and reproduction commands are in [T07 Final Statistical Analysis](T07_Final_Statistical_Analysis.md); decision record, human reliability and verification are in [T07 Hypothesis Conclusions](../../results/experiment/T07_hypothesis_conclusions.md), [T07 Human Reliability](../../results/experiment/T07_human_reliability.md) and [T07 Verification Report](../../results/experiment/T07_verification_report.md). The 22 December 2026 full non-integration suite passed **253 tests, 8 deselected**, including 30 new T07 helper/privacy/human-validation tests; integration tests were not rerun to avoid opening held-out corpus text.

## 7. Known limitations
T04R/T05–T07 and T06 distributed code is integrated and validated with local synthetic tests; actual T04R 8B synthetic screen results are supplied and integrated, and the held-out Kaggle fallback was executed externally and analyzed in T07, but no GPU inference was run by the repository documentation/analysis tasks and the two-replica or full three-worker distributed execution modes remain unmeasured. Tests include successful and permanently failing workers, resume, sealed mock analysis, disjoint 150/150/200 distributed scheduling with 25/25/0 repeats and sealed 300-essay Kaggle fallback; the integration suite was not rerun to avoid opening held-out corpus text. Private session loss can lose checkpoints; the qualitative evidence-review sample was not exported before Kaggle session expiry, so manual quote relevance/support review is unavailable and raw quotes/justifications remain unavailable. Download authorized outputs and preserve local artifacts. Manual authorization/eligibility and qualitative evidence review require human decisions. T07 limitations include fallback n=300 reduced precision/power, Names-only failures (4 unique essays; 8 rows), severe central compression/under-scoring and higher MAE than the constant baseline, high-confidence severe errors, exact-quote status not implying relevance/support, tiny human-linked subset (n=9/300, unstable macro QWK bootstrap), single model/sample, optional docs/08 discrimination diagnostics not computed, and no classroom deployment readiness claim. Final report, slides, demo and AI declaration remain separate deliverables; no placeholder results may be presented as measured. The 102-ID preliminary proposal is historical and is not an approval or frozen sample; the frozen 500-essay packet exists privately and its 300-essay Kaggle fallback was analyzed in T07.
