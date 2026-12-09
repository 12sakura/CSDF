#!/bin/bash
# Train CSDF (Dual-LoRA + Hierarchical Content Modeling + CPP + SPL)
# Usage: bash scripts/csdf/train.sh [GPU_ID]
set -euo pipefail
cd "$(dirname "$0")/../.."

GPU=${1:-0}
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=$GPU
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python csdf/train.py \
  --datanum=500 \
  --epochs=2 \
  --lr=1e-4 \
  --beta=0.05 \
  --seed=42 \
  --local_window=8 \
  --mid_window=32 \
  --gamma1=0.3 \
  --gamma2=0.5 \
  --cpp_margin=0.5 \
  --cpp_beta=0.5 \
  --eval_fusion_alpha=0.3 \
  --norm_mode=sigmoid \
  --norm_temp_mode=std \
  --task_name=csdf_trained \
  --ckpt_dir=./ckpt/csdf_trained \
  --train_dataset=./data/ai_detection_500_polish.raw_data.json \
  --eval_dataset=./data/polish/gpt-4o/xsum_polish_gpt-4o.raw_data.json \
  --output_file=./results/csdf_trained
