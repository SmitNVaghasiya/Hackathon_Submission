#!/usr/bin/env bash
set -euo pipefail

DATA_DIR="${1:-./data}"
MODEL_PATH="${2:-./pickle/model.pkl}"
OUTPUT_PATH="${3:-./output/predictions.csv}"

mkdir -p "$(dirname "$OUTPUT_PATH")"

FEATURES_PATH="$(dirname "$OUTPUT_PATH")/features.csv"

python src/generate_features.py \
  --data-dir "$DATA_DIR" \
  --out "$FEATURES_PATH"

python src/predict.py \
  --features "$FEATURES_PATH" \
  --model "$MODEL_PATH" \
  --output "$OUTPUT_PATH"

echo "Done. Predictions written to $OUTPUT_PATH"
