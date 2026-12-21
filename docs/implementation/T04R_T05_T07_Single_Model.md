# Single-model continuation — execution runbook
**Status: code and synthetic/mock tests only. No candidate authorization, model performance or held-out results are asserted.**

## 1. Integrate and validate locally
Merge additive/revised files from the supplied integration archive into your existing Git working tree. Never replace .git, existing corpus, private data, or virtualenv. Preserve the initial protocol SHA-256 c0c62469c6a08d66d190cf386809add8cb3848260b685ed85951709ff60ecdfa. Run existing unit/integration suites and the new lightweight synthetic tests:
```bash
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -p test_single_model_experiment.py
make test
make test-integration
```
Review the amendment; commit code and aggregate historical benchmark only, no private files or final authorization. No historical commit rewrites, no push until candidate decides.

## 2. T04R synthetic screen
Use T04R_Qwen3_8B_Kaggle.ipynb and T04R_cloud_code.zip on a private Kaggle T4×2 session. The screen tests the original prompt first. If structurally unsuccessful, it tries explicit JSON guidance v2 on synthetic examples. The model remains Qwen/Qwen3-8B (revision b968826d9c46dd6066d109eabc6255188de91218). Download the successful synthetic JSON report (look for score_feasible); inspect selected batch size and prompt variant. Do not launch real data if neither variant passes. Preserve session and cached model. If runtime fails, record failure; do not replace it silently with a new checkpoint.

## 3. Local development-only pilot
The source has conflicting license statements; student writing can contain identifying information. The candidate must independently resolve permission for this specific hosted processing, review the 30 source rubric descriptors, and review eligible essays and privacy flags before uploading text. If clearance is absent, do not upload any corpus or packet. Use T01 audit/linkage artifacts locally, never upload them. Conservative ID proposal:
```bash
P=results/private/experiment
mkdir -p "$P"
python scripts/propose_eligible_ids.py --scope development \
  --ledger results/private/audit/linkage_private_ledger.json \
  --near-duplicates results/private/audit/near_duplicates_private.json \
  --output "$P/dev_eligible_PROPOSAL.json"
```
Review/edit proposal into dev_eligible_APPROVED.json (JSON list), excluding unresolved records. Copy config/experiment_authorization.template.json into private path as experiment_authorization.json, complete it truthfully for development n=20 (or 20–30) only if all gates cleared. This is a candidate attestation, not approval by the code. Select the *measured* successful prompt and batch size (below just an example). Use the same Python environment throughout locally.
```bash
export AES_PROMPT_VARIANT=original  # or explicit_json_v2 if that actually passed
SCREEN=results/benchmark/ACTUAL_SUCCESSFUL_SCREEN.json
python scripts/prepare_experiment_packet.py --scope development --authorization "$P/experiment_authorization.json" \
  --eligible-ids "$P/dev_eligible_APPROVED.json" --screen "$SCREEN" --n 20 --batch-size 2 --workers 2
```
The script prints the private packet directory and writes aggregate provenance. Inspect selected text locally before any transfer; do not transfer if any gate unresolved. Only the approved scorer_packet.json and exact authorization JSON go to the private hosted environment. Gold, manifest, student IDs, demographics, raw-rater data and source CSVs stay local. If the private upload method itself is not permitted, stop. Attach new T05_cloud_code.zip/input and private authorized packet. Add cells from notebooks/kaggle_experiment_continuation.ipynb to the existing T04R session. Change input paths, then run. Notebook downloads only public-safe report by default. Do not publish Kaggle notebook versions containing restricted inputs or outputs. Review both score coverage (proposed 95% three-arm complete), quote/format compliance, failures, rate and runtime. Keep exact original/v2 identity across pilot and final; do not optimize on held-out data.

## 4. Precision and final freeze
Development-only planning simulation (run separately; may take time):
```bash
python scripts/plan_sample_size.py --sizes 100,200,300 --simulations 100 --replicates 199 \
  --output results/experiment/development_precision_simulation.json
```
This reduced Monte Carlo planning sensitivity is not measured power. Central assumed baseline .45 QWK and +.05 gain, alternate +.03/+ .10; examine achieved simulation effect, joint Holm rejection and paired CI half-width. Candidate target power .80 and half-width .05; record if attainable n misses targets. Increase simulations if budget permits. Use observed pilot throughput and wall clock: for n test essays and r repeat subset, (3n+6r) scheduled requests before retry overhead; reserve time for analysis/report/slides. Target n=200, r=50 means 900 requests. Contingency n=100, r=50 means 600. Only choose n and r with explicit justification before test sampling; the script will not authorize that choice. Additional repeat runs are retained separately, not averaged.

Once pilot and precision results reviewed and hosted process approved, create test eligibility list from existing linkage/near-duplicate ledgers using --scope test, manually clear all exclusions. Complete a separate private test authorization, including held_out_sampling_authorized, reviewed pilot/precision, sample size rationale and repeat_subset_n. Then:
```bash
python scripts/prepare_experiment_packet.py --scope test --authorization "$P/test_authorization/experiment_authorization.json" \
  --eligible-ids "$P/test_eligible_APPROVED.json" --screen "$SCREEN" --pilot-report results/experiment/ACTUAL_PILOT_REPORT.json \
  --n 200 --batch-size 2 --workers 2 --repeat-n 50
```
Use approved actual values. Review sampled text; no data transfer without approval. Record exact provenance hashes, batch, runtime and generation, model/prompt, sample n, repeats and candidate decision in dated amendment; commit the freeze. Only after this commit, complete private final_freeze_receipt.json with actual full Git commit, hashes, signed candidate/date and all genuine gates. Original JSON remains unchanged. Then transfer only exact scorer packet, test authorization and freeze receipt privately, not gold or manifest. Run continuation notebook with FREEZE_FILE set; no tuning, no stopping based on accuracy.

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

## 6. Known limitations
T04R/T05–T07 code was validated using local synthetic tests, not GPU execution. Tests include successful and permanently failing workers, resume and sealed mock analysis; actual full preexisting pytest suites require candidate environment. Cloud code untested on current T4 runtime. Private session loss can lose checkpoints; download authorized outputs and preserve local artifacts. Manual authorization/eligibility and qualitative evidence review require human decisions. Actual durations, sample size, power, QWK/MAE, human reliability, report and slides remain pending; no placeholder results may be presented as measured.
