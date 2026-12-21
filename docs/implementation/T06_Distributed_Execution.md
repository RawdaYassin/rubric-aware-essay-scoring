# T06 distributed 500/300+200 plan

**Status (21 December 2026): T06 distributed integration is complete and locally validated with synthetic tests only; the approved configuration is recorded in `config/main_evaluation.distributed.json` and the dated protocol amendment. No final sample, packet, test authorization, freeze, model inference or student-essay scoring has been generated. The development pilot must pass and be reviewed first.**

Candidate approved use of two Kaggle T4 GPUs plus one Colab T4 to avoid duplication. After pilot and precision review, freeze 500 unique official eligible test essays with 50 repeat essays. Deterministic stratified nested 300 subset for Kaggle; 200 complement Colab. Repeat subset drawn only from Kaggle 300, then stratified 25/25 split across Kaggle workers. Each worker has 600 requests (Kaggle 150 essays × 3 + 25 × 6; Colab 200 × 3). Same model, prompt, seed, scores, rubric and generation identity; no overlapping essays. Keep Kaggle pilot unchanged. Full sample primary if all three workers complete; operational Colab-failure contingency is the predesignated Kaggle 300, chosen before score inspection and disclosed. Never select based on QWK or desirable results. Repeats assess consistency on Kaggle only.

## Local after successful pilot
Use existing reviewed eligible list from revised main-scoring rule (do not overwrite local audit artifacts). Record actual pilot coverage, projected runtime, development simulation, candidate decision, accuracy-blind fallback and both-platform private-processing approval in amendment. Private test authorization must set platform "private_kaggle_colab", sample_n 500, repeat_subset_n 50, scope test, and genuine reviewed gates. Keep template and initial config unchanged. Run:
```bash
export AES_PROMPT_VARIANT=explicit_json_v2
PYTHONPATH=src .venv/bin/python scripts/prepare_experiment_packet.py \
  --scope test --authorization "$AUTH" --eligible-ids "$IDS" \
  --screen results/benchmark/qwen3-8b-targeted/targeted_explicit_json_v2.json \
  --pilot-report "$PILOT_REPORT" --n 500 --batch-size 1 --workers 3 --repeat-n 50
```
Review selected essays locally for privacy, no transfer without approval. Commit dated final freeze using candidate decisions, exact packet and manifest digests and provenance; complete private final_freeze_receipt.json with actual git commit and required true attestations. Create T06_Frozen_Test_Packet.zip with only scorer_packet.json, experiment_authorization.json, final_freeze_receipt.json. No gold, manifest or IDs. Full scorer packet shared to both private systems to verify same digest, but each worker only renders its assigned essays. Run distributed notebook cells: Colab PLATFORM=colab, Kaggle PLATFORM=kaggle in existing Kaggle session. Both pinned environments verified before inference. Do not publish notebook outputs, student text or private prediction archives.
 
## Local consolidation
Copy both private downloaded worker archives to an ignored local folder. Set PACKET to original local scorer packet, PRIVATE to absolute path under results/private/experiment/distributed, GOLD to matching local gold. 
```bash
export AES_PROMPT_VARIANT=explicit_json_v2
python scripts/transfer_worker_bundle.py import --packet "$PACKET" --private-root "$PRIVATE" --workers 0,1 --zip "$KAGGLE_BUNDLE"
python scripts/transfer_worker_bundle.py import --packet "$PACKET" --private-root "$PRIVATE" --workers 2 --zip "$COLAB_BUNDLE"
python scripts/consolidate_experiment.py --packet "$PACKET" --private-root "$PRIVATE" --predictions "$PRIVATE/PRIVATE_predictions_500.json" --report results/experiment/main_execution_report.json
python scripts/analyze_experiment.py --gold "$GOLD" --predictions "$PRIVATE/PRIVATE_predictions_500.json" --output results/experiment/final_analysis.json
```
If and only if Colab fails operationally and recovery is not feasible, record dated decision before inspecting scores; import Kaggle workers only, use consolidation --fallback-reason "actual operational reason" and analyze resulting fallback predictions with matching original gold. Code filters gold to the sealed Kaggle 300; no extra sampling, no post-result switching. Report 300 as contingency and reduced simulated power. Worker bundles contain opaque keys, scores, confidence, validation and integrity envelopes; no essay text or raw responses. Still private. Keep T03 private artifacts in originating sessions for manual evidence review. Colab/Kaggle sessions may time out; actual GPU throughput is not yet validated for this distributed plan. Full packet transfer and private output download must be permitted on both platforms.
 
## Validation
Existing four T05 synthetic tests passed. New synthetic 500-essay test verifies stratified disjoint schedule (150/150/200 and repeats 25/25/0), 600 requests each (1,800 total), full 500 consolidation/analysis and sealed 300 Kaggle fallback. Full non-integration suite: **223 passed, 8 deselected**. No real inference, no test data read, no actual final sample frozen. Original protocol untouched (`config/protocol.initial.json` SHA-256 `c0c62469c6a08d66d190cf386809add8cb3848260b685ed85951709ff60ecdfa`). Candidate's existing pilot packet, private artifacts and earlier eligibility amendments unchanged.
