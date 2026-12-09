#!/bin/bash
# Download the official pretrained CSDF checkpoint from HuggingFace Hub
# Usage: bash scripts/setup/download_csdf_checkpoint.sh
set -euo pipefail
cd "$(dirname "$0")/../.."

huggingface-cli download luo2466/csdf \
  --local-dir ./ckpt/csdf_gpt-neo-2.7B_500_lr1e-4_ep2_g1-0.3_g2-0.5_w0.3
