#!/bin/bash
# Evaluate ImBD (SPO) baseline across polish, rewrite, expand, and generation tasks
# Usage: bash scripts/eval_spo.sh [all|polish|rewrite|expand|generation] [CKPT_DIR]
set -euo pipefail
cd "$(dirname "$0")/../.."

TASK=${1:-all}
CKPT=${2:-./ckpt/ai_detection_polish_500_spo_lr_0.0001_beta_0.05_a_1}

run_eval() {
  local T=$1
  local BASEMODEL=$2
  local DATASET=$3
  python other_models/imbd/run_spo.py \
    --eval_only \
    --from_pretrained="$CKPT" \
    --cache_dir=./models \
    --output_file="./results/imbd/${T}/${BASEMODEL}" \
    --eval_dataset="./data/${T}/${BASEMODEL}/${DATASET}_${T}_${BASEMODEL}.raw_data.json"
}

if [[ "$TASK" == "all" || "$TASK" == "polish" ]]; then
  echo "=== Evaluating ImBD (SPO) on polish ==="
  for BASEMODEL in "gpt-4o" "gpt-3.5-turbo"; do
    for DATASET in "xsum" "writing" "pubmed"; do
      run_eval polish "$BASEMODEL" "$DATASET"
    done
  done
  for BASEMODEL in "Qwen2-7B" "Llama-3-8B" "Mistral-7B" "Deepseek-7b"; do
    for DATASET in "xsum" "writing" "squad"; do
      run_eval polish "$BASEMODEL" "$DATASET"
    done
  done
fi

if [[ "$TASK" == "all" || "$TASK" == "rewrite" ]]; then
  echo "=== Evaluating ImBD (SPO) on rewrite ==="
  for BASEMODEL in "gpt-4o" "gpt-3.5-turbo"; do
    for DATASET in "xsum" "writing" "pubmed"; do
      run_eval rewrite "$BASEMODEL" "$DATASET"
    done
  done
  for BASEMODEL in "Qwen2-7B" "Llama-3-8B" "Mistral-7B" "Deepseek-7b"; do
    for DATASET in "xsum" "writing" "squad"; do
      run_eval rewrite "$BASEMODEL" "$DATASET"
    done
  done
fi

if [[ "$TASK" == "all" || "$TASK" == "expand" ]]; then
  echo "=== Evaluating ImBD (SPO) on expand ==="
  for BASEMODEL in "gpt-4o" "gpt-3.5-turbo" "Qwen2-7B" "Llama-3-8B" "Mistral-7B" "Deepseek-7b"; do
    run_eval expand "$BASEMODEL" "xsum"
  done
fi

if [[ "$TASK" == "all" || "$TASK" == "generation" ]]; then
  echo "=== Evaluating ImBD (SPO) on generation ==="
  for BASEMODEL in "gpt-3.5-turbo" "gpt-4o" "Qwen2-7B" "Llama-3-8B" "Mistral-7B" "Deepseek-7b"; do
    run_eval generation "$BASEMODEL" "xsum"
  done
fi
