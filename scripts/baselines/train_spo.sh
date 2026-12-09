#!/bin/bash
# Train ImBD (SPO) baseline on English and/or multilingual (Spanish, Portuguese, Chinese) datasets
# Usage: bash scripts/train_spo.sh [english|multilang|all]
set -euo pipefail
cd "$(dirname "$0")/../.."

MODE=${1:-english}

if [[ "$MODE" == "english" || "$MODE" == "all" ]]; then
  echo "=== Training ImBD (SPO) on English (500 pairs) ==="
  python other_models/imbd/run_spo.py \
    --datanum=500 \
    --task_name=ai_detection_polish_500 \
    --epochs=2 \
    --lr=1e-4 \
    --beta=0.05
fi

if [[ "$MODE" == "multilang" || "$MODE" == "all" ]]; then
  for LANGUAGE in "Spanish" "Portuguese" "Chinese"; do
    echo "=== Training ImBD (SPO) on ${LANGUAGE} (500 pairs) ==="
    python other_models/imbd/run_spo.py \
      --datanum=500 \
      --task_name="${LANGUAGE}_polish_500" \
      --epochs=2 \
      --lr=1e-4 \
      --beta=0.05 \
      --train_dataset="./data/multilang/data/${LANGUAGE}_train_500_polish_gpt-3.5-turbo.raw_data.json" \
      --eval_dataset="./data/multilang/data/${LANGUAGE}_test_150_polish_gpt-3.5-turbo.raw_data.json"
  done
fi
