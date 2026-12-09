# What and How: A Content-Style Dual-View Framework for Machine-Revised Text Detection (AAAI 2027)

[![Conference](https://img.shields.io/badge/AAAI-2027-blue.svg)](https://aaai.org/)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-luo2466%2Fcsdf-yellow.svg)](https://huggingface.co/luo2466/csdf)
[![License](https://img.shields.io/badge/License-Apache_2.0-green.svg)](LICENSE)

**Authors:** Zhe Luo<sup>1</sup>, Di Wu<sup>1,2\*</sup>, Xuezheng Liu<sup>1</sup>, Chunyu Guo<sup>1</sup>, Guocong Quan<sup>1</sup>

<sup>1</sup> Sun Yat-sen University, Guangzhou, China  
<sup>2</sup> Key Laboratory of Machine Intelligence and Advanced Computing (Sun Yat-sen University), Ministry of Education, China  
<sup>\*</sup> Corresponding author

Official PyTorch implementation of our **AAAI 2027** paper **CSDF** (*What and How: A Content-Style Dual-View Framework for Machine-Revised Text Detection*), together with full reproduction scripts for all evaluated baselines.

CSDF jointly models **Content** (*"what is written"*) in the representation space and **Style** (*"how it is written"*) in the distribution space on top of a single frozen `EleutherAI/gpt-neo-2.7B` backbone equipped with two lightweight view-specific LoRA adapters:
- **Content View**: **Hierarchical Content Modeling (HCM)** extracts local (window 8), mid-range (window 32), global, and cross-scale fused semantic representations from hidden states; **Content Preference Perception (CPP)** enforces intra-level separation and inter-level decorrelation.
- **Style View**: **Style Preference Learning (SPL)** aligns token-level probability distributions and scores texts via conditional probability curvature, normalized with the training-set Youden threshold and standard deviation.

---

## Repository Structure

```text
.
├── ckpt/
│   └── csdf_gpt-neo-2.7B_500_lr1e-4_ep2_g1-0.3_g2-0.5_w0.3/                 # Pretrained CSDF checkpoint (~28 MB: dual LoRA + HCM + normalizer)
├── data/                           # 500 training pairs + multi-domain, multi-task & multilingual test sets
├── csdf/                           # CSDF framework (our method)
│   ├── model.py                    # CSDFModel (frozen GPT-Neo-2.7B + view-specific style/content LoRA)
│   ├── hcm.py                      # Hierarchical Content Modeling (local / mid-range / global / cross-scale)
│   ├── cpp.py                      # Content Preference Perception (intra-level & inter-level losses)
│   ├── spl.py                      # Style Preference Learning & analytic curvature
│   ├── normalization.py            # Training-set Youden-threshold sigmoid normalizer
│   ├── train.py                    # CSDF training & evaluation entry point
│   ├── eval.py                     # Batch CSDF evaluation & branch-score export
│   ├── engine.py                   # Training / evaluation loop
│   ├── dataset.py                  # Dataset loader
│   └── metrics.py                  # AUROC / PR-AUC utilities
├── other_models/                   # All baseline methods
│   ├── imbd/                       # ImBD (SPO) baseline
│   ├── baselines.py                # Likelihood, Entropy, LogRank
│   ├── detect_llm.py               # LRR, NPR
│   ├── dna_gpt.py                  # DNA-GPT
│   ├── detect_gpt.py               # DetectGPT
│   ├── fast_detect_gpt.py          # Fast-DetectGPT
│   ├── supervised.py               # RoBERTa-base / RoBERTa-large
│   └── data_builder.py             # Dataset generation utility
├── scripts/
│   ├── csdf/                       # CSDF training, evaluation & multilingual scripts
│   │   ├── train.sh                # Train CSDF from scratch (500 pairs, 2 epochs, <10 min on A6000)
│   │   ├── eval.sh                 # Evaluate CSDF across all 4 tasks
│   │   ├── eval_polish.sh          # Evaluate CSDF on polish task (Tables 1 & 3)
│   │   ├── eval_rewrite.sh         # Evaluate CSDF on rewrite task
│   │   ├── eval_expand.sh          # Evaluate CSDF on expand task
│   │   ├── eval_generation.sh      # Evaluate CSDF on generation task
│   │   └── train_multilang.sh      # Train & evaluate CSDF on Spanish, Portuguese, Chinese (Table 5)
│   ├── baselines/                  # Baseline reproduction scripts
│   │   ├── train_spo.sh            # Train ImBD baseline (English / multilingual)
│   │   ├── eval_spo.sh             # Evaluate ImBD baseline across tasks (polish/rewrite/expand/generation)
│   │   ├── eval_other_models_*.sh  # Evaluate metric-based baselines across tasks
│   │   ├── eval_supervised.sh      # Evaluate RoBERTa-base / RoBERTa-large baselines
│   │   ├── eval_truncation.sh      # Evaluate truncation sensitivity
│   │   ├── run_inference.sh        # Single-text inference demo (ImBD)
│   │   └── test_speed.sh           # Measure inference latency
│   └── setup/                      # Model download & dataset construction scripts
│       ├── download_csdf_checkpoint.sh # Download official pretrained CSDF checkpoint from HuggingFace
│       ├── download_model.sh       # Download GPT-Neo-2.7B backbone
│       ├── download_other_models.sh# Download baseline surrogate models (T5-3B, GPT-J, RoBERTa, etc.)
│       ├── download_*_checkpoint.sh# Download official ImBD checkpoints
│       └── build_data.sh           # Build custom machine-revised text datasets
├── tools/                          # Data building, truncation, word-count & result summary utilities
├── requirements.txt
└── LICENSE
```

---

## Step 1: Environment Setup

```bash
conda create -n csdf python=3.10 -y
conda activate csdf
pip install -r requirements.txt
```

---

## Step 2: Download Backbone & Baseline Models

Download the official pretrained CSDF checkpoint (~28 MB) from HuggingFace ([luo2466/csdf](https://huggingface.co/luo2466/csdf)):
```bash
bash scripts/setup/download_csdf_checkpoint.sh
```

Download the frozen `EleutherAI/gpt-neo-2.7B` backbone required by CSDF and ImBD (cached under `./models`):
```bash
bash scripts/setup/download_model.sh
```

If you also want to reproduce the metric-based and supervised baselines (`DetectGPT`, `NPR`, `Fast-DetectGPT`, `RoBERTa-base/large`), download their surrogate/backbone models:
```bash
bash scripts/setup/download_other_models.sh
```

> Note: If you skip `download_model.sh`, `EleutherAI/gpt-neo-2.7B` will be downloaded automatically from HuggingFace Hub on the first run.

---

## Step 3: Evaluate CSDF (Using the Provided Checkpoint)

We provide the final trained CSDF checkpoint in `ckpt/csdf_gpt-neo-2.7B_500_lr1e-4_ep2_g1-0.3_g2-0.5_w0.3/` (~28 MB), trained on 500 GPT-3.5-polished sample pairs (`data/ai_detection_500_polish.raw_data.json`).

### Evaluate Across All Four Tasks (Polish / Rewrite / Expand / Generation)
```bash
# Evaluate all 4 tasks (closed-source & open-source models)
bash scripts/csdf/eval.sh all 0 ./ckpt/csdf_gpt-neo-2.7B_500_lr1e-4_ep2_g1-0.3_g2-0.5_w0.3

# Or run each task individually
bash scripts/csdf/eval_polish.sh 0 ./ckpt/csdf_gpt-neo-2.7B_500_lr1e-4_ep2_g1-0.3_g2-0.5_w0.3
bash scripts/csdf/eval_rewrite.sh 0 ./ckpt/csdf_gpt-neo-2.7B_500_lr1e-4_ep2_g1-0.3_g2-0.5_w0.3
bash scripts/csdf/eval_expand.sh 0 ./ckpt/csdf_gpt-neo-2.7B_500_lr1e-4_ep2_g1-0.3_g2-0.5_w0.3
bash scripts/csdf/eval_generation.sh 0 ./ckpt/csdf_gpt-neo-2.7B_500_lr1e-4_ep2_g1-0.3_g2-0.5_w0.3
```

### Evaluate on a Single Dataset
```bash
python csdf/eval.py \
  --ckpt ./ckpt/csdf_gpt-neo-2.7B_500_lr1e-4_ep2_g1-0.3_g2-0.5_w0.3 \
  --out ./results/demo \
  --datasets data/polish/gpt-4o/xsum_polish_gpt-4o.raw_data.json
```

---

## Step 4: Train CSDF & Multilingual Experiments

### Train CSDF from Scratch (500 sample pairs, 2 epochs, ~8 min on 1x A6000)
```bash
bash scripts/csdf/train.sh 0
```

### Run Multilingual Experiments (Spanish, Portuguese, Chinese — Table 5)
```bash
bash scripts/csdf/train_multilang.sh 0
```

---

## Step 5: Reproduce Baselines

### 1. ImBD Baseline
```bash
# Train ImBD on 500 pairs (or download official ImBD checkpoint via scripts/setup/download_full_checkpoint.sh)
bash scripts/baselines/train_spo.sh

# Evaluate ImBD on all tasks (or pass polish / rewrite / expand / generation)
bash scripts/baselines/eval_spo.sh all

# Multilingual ImBD
bash scripts/baselines/train_spo.sh multilang
```

### 2. Metric-Based Baselines (Likelihood, Entropy, LogRank, LRR, NPR, DNA-GPT, DetectGPT, Fast-DetectGPT)
```bash
bash scripts/baselines/eval_other_models_polish.sh
bash scripts/baselines/eval_other_models_rewrite.sh
bash scripts/baselines/eval_other_models_expand.sh
bash scripts/baselines/eval_other_models_generation.sh
```

### 3. Supervised Baselines (RoBERTa-base / RoBERTa-large)
```bash
bash scripts/baselines/eval_supervised.sh
```

### 4. Inference Speed & Custom Data Generation
```bash
bash scripts/baselines/test_speed.sh
bash scripts/setup/build_data.sh
```

---

## Main Results (AUROC)

### Closed-Source Polished Texts (Table 1, Avg. across XSum / Writing / PubMed)

| Method | GPT-3.5 | GPT-4o | GPT-5.6 | Claude-sonnet-5 | Gemini-3.5 | Grok-4.5 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Fast-DetectGPT | 0.7933 | 0.6931 | 0.6326 | 0.4506 | 0.5236 | 0.2836 |
| DetectGPT | 0.6915 | 0.6867 | 0.7442 | 0.8707 | 0.6842 | 0.6583 |
| ImBD | 0.9431 | 0.8852 | 0.8224 | 0.6289 | 0.6435 | 0.6314 |
| **CSDF (Ours)** | **0.9620** | **0.9683** | **0.8910** | **0.9082** | **0.9646** | **0.9364** |

### Open-Source Polished Texts (Table 3, Avg. across XSum / SQuAD / Writing)

| Method | Qwen2-7B | Llama-3-8B | Mistral-7B | DeepSeek-7B | **Avg.** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Fast-DetectGPT | 0.7323 | 0.8870 | 0.8164 | 0.8687 | 0.8261 |
| ImBD | 0.9338 | 0.9759 | 0.9455 | 0.9567 | 0.9530 |
| **CSDF (Ours)** | **0.9936** | **0.9880** | **0.9866** | **0.9693** | **0.9844** |

### Multilingual Detection (Table 5)

| Method | Spanish | Portuguese | Chinese | **Avg.** |
| :--- | :---: | :---: | :---: | :---: |
| Fast-DetectGPT | 0.6627 | 0.5445 | 0.8060 | 0.6711 |
| ImBD | 0.8369 | 0.8333 | 0.8717 | 0.8473 |
| **CSDF (Ours)** | **0.9435** | **0.9552** | **0.8914** | **0.9300** |

---

## Citation

If you find this work useful in your research, please consider citing our paper:

```bibtex
@inproceedings{luo2027what,
  title     = {What and How: A Content-Style Dual-View Framework for Machine-Revised Text Detection},
  author    = {Luo, Zhe and Wu, Di and Liu, Xuezheng and Guo, Chunyu and Quan, Guocong},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year      = {2027}
}
```

## Acknowledgments & License

This codebase builds upon [ImBD](https://github.com/Jiaqi-Chen-00/ImBD) and [Fast-DetectGPT](https://github.com/baoguangsheng/fast-detect-gpt). This project is released under the Apache-2.0 License. See [LICENSE](LICENSE) for details.
