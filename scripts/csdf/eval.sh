#!/bin/bash
# Comprehensive CSDF evaluation across all four machine-revised tasks:
#   polish, rewrite, expand, and generation (closed-source & open-source models)
#
# Usage:
#   bash scripts/csdf/eval.sh [all|polish|rewrite|expand|generation] [GPU_ID] [CKPT_DIR]
# Examples:
#   bash scripts/csdf/eval.sh                      # evaluate all 4 tasks on GPU 0
#   bash scripts/csdf/eval.sh polish 0             # evaluate polish task only (Tables 1 & 3)
#   bash scripts/csdf/eval.sh rewrite 0 ./ckpt/csdf_gpt-neo-2.7B_500_lr1e-4_ep2_g1-0.3_g2-0.5_w0.3
set -euo pipefail
cd "$(dirname "$0")/../.."

TASK=${1:-all}
GPU=${2:-0}
CKPT=${3:-./ckpt/csdf_gpt-neo-2.7B_500_lr1e-4_ep2_g1-0.3_g2-0.5_w0.3}
OUT_ROOT=./results/csdf

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=$GPU

if [[ "$TASK" == "all" ]]; then
  TASKS=("polish" "rewrite" "expand" "generation")
else
  TASKS=("$TASK")
fi

for T in "${TASKS[@]}"; do
  mapfile -t DATASETS < <(
    find "data/${T}" -type f -name "*.raw_data.json" ! -name "*.perturbation_*" | sort
  )
  if [[ ${#DATASETS[@]} -eq 0 ]]; then
    echo "[warn] No datasets found under data/${T}, skipping."
    continue
  fi
  echo "=== Evaluating CSDF on task: ${T} (${#DATASETS[@]} datasets) ==="
  python csdf/eval.py \
    --ckpt "$CKPT" \
    --out "${OUT_ROOT}/${T}" \
    --datasets "${DATASETS[@]}"
done
