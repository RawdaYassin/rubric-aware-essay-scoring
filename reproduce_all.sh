#!/usr/bin/env bash
# Replay original, verified analysis from Git history; no GPU or inference.
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$PWD"
PYTHON="${PYTHON:-$ROOT/.venv/bin/python}"
PRIVATE="$ROOT/results/private/experiment"
PACKET="$PRIVATE/test/18cdaf15c8b01592/scorer_packet.json"
GOLD="$PRIVATE/test/18cdaf15c8b01592/gold_LOCAL_ONLY.json"
PRED="$PRIVATE/distributed/PRIVATE_predictions_300.json"
HUMAN="$PRIVATE/human_reference_PRIVATE.json"
OUTPUT="$ROOT/results/reproduced"
HIST="$(mktemp -d)"
trap 'rm -rf "$HIST"' EXIT
git archive f0837b8e40eabb06c1e04effe6e966ef068afd98 | tar -x -C "$HIST"
mkdir -p "$OUTPUT"
export AES_PROJECT_ROOT="$HIST" AES_PROMPT_VARIANT=explicit_json_v2
"$PYTHON" "$HIST/scripts/analyze_experiment.py" --gold "$GOLD" --predictions "$PRED" \
  --human-reference "$HUMAN" --output "$OUTPUT/final_analysis.json"
"$PYTHON" "$HIST/scripts/t07_extended_analysis.py" --packet "$PACKET" --gold "$GOLD" --predictions "$PRED" \
  --final-analysis "$OUTPUT/final_analysis.json" --execution-report "$ROOT/results/main_execution_report.json" \
  --human-reference "$HUMAN" --output "$OUTPUT/final_error_analysis.json" \
  --tables-dir "$OUTPUT/tables" --figures-dir "$OUTPUT/figures"
cmp "$OUTPUT/final_analysis.json" results/final_analysis.json
cmp "$OUTPUT/final_error_analysis.json" results/final_error_analysis.json
echo "Original analysis and diagnostic JSON reproduced; see $OUTPUT"
