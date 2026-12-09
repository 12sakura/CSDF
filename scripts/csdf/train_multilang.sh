#!/bin/bash
# Train and evaluate CSDF on Spanish, Portuguese, and Chinese (Table 5)
# Usage: bash scripts/csdf/train_multilang.sh [GPU_ID]
set -euo pipefail
cd "$(dirname "$0")/../.."

GPU=${1:-0}
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=$GPU
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

for LANG in Spanish Portuguese Chinese; do
  echo "=== Training & Evaluating CSDF on ${LANG} ==="
  python csdf/train.py \
    --datanum=500 \
    --epochs=2 \
    --lr=1e-4 \
    --beta=0.05 \
    --seed=42 \
    --eval_fusion_alpha=0.3 \
    --norm_mode=sigmoid \
    --norm_temp_mode=std \
    --task_name="csdf_multilang_${LANG}" \
    --ckpt_dir="./ckpt/multilang/${LANG}" \
    --train_dataset="./data/multilang/data/${LANG}_train_500_polish_gpt-3.5-turbo.raw_data.json" \
    --eval_dataset="./data/multilang/data/${LANG}_test_150_polish_gpt-3.5-turbo.raw_data.json" \
    --output_file="./results/multilang/${LANG}"

  python csdf/eval.py \
    --ckpt "./ckpt/multilang/${LANG}" \
    --out "./results/multilang_eval/${LANG}" \
    --datasets "./data/multilang/data/${LANG}_test_150_polish_gpt-3.5-turbo.raw_data.json"
done
