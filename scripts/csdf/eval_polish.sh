#!/bin/bash
# Evaluate CSDF on the polish task (closed-source & open-source models)
# Usage: bash scripts/csdf/eval_polish.sh [GPU_ID] [CKPT_DIR]
set -euo pipefail
exec bash "$(dirname "$0")/eval.sh" polish "${1:-0}" "${2:-./ckpt/csdf_gpt-neo-2.7B_500_lr1e-4_ep2_g1-0.3_g2-0.5_w0.3}"
