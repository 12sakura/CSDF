# What and How: A Content-Style Dual-View Framework for Machine-Revised Text Detection (AAAI 2027)

[![Conference](https://img.shields.io/badge/AAAI-2027-blue.svg)](https://aaai.org/)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-luo2466%2Fcsdf-yellow.svg)](https://huggingface.co/luo2466/csdf)
[![License](https://img.shields.io/badge/License-Apache_2.0-green.svg)](LICENSE)

**Authors:** Zhe Luo<sup>1</sup>, Di Wu<sup>1,2\*</sup>, Xuezheng Liu<sup>1</sup>, Chunyu Guo<sup>1</sup>, Guocong Quan<sup>1</sup>

<sup>1</sup> Sun Yat-sen University, Guangzhou, China  
<sup>2</sup> Key Laboratory of Machine Intelligence and Advanced Computing (Sun Yat-sen University), Ministry of Education, China  
<sup>\*</sup> Corresponding author

The complete version of our paper is available at <http://arxiv.org/abs/2612.14875>.

---

## Step 1: Environment Setup

```bash
conda create -n csdf python=3.10 -y
conda activate csdf
pip install -r requirements.txt
```

---

## Step 2: Download Models

Download the frozen `EleutherAI/gpt-neo-2.7B` backbone required by CSDF and ImBD (cached under `./models`):
```bash
bash scripts/setup/download_model.sh
```

(**Optional**) If you also want to reproduce the metric-based and supervised baselines (`DetectGPT`, `NPR`, `Fast-DetectGPT`, `RoBERTa-base/large`), download their surrogate/backbone models:
```bash
bash scripts/setup/download_other_models.sh
```

(**Optional**) Download our pretrained CSDF checkpoint (~28 MB) from HuggingFace ([luo2466/csdf](https://huggingface.co/luo2466/csdf)):
```bash
bash scripts/setup/download_csdf_checkpoint.sh
```

> Note: If you skip `download_model.sh`, `EleutherAI/gpt-neo-2.7B` will be downloaded automatically from HuggingFace Hub on the first run.

---

## Step 3: Train

### Train CSDF
```bash
bash scripts/csdf/train.sh 0
```

### Run Multilingual Experiments
```bash
bash scripts/csdf/train_multilang.sh 0
```

---

## Step 4: Evaluate

We provide the final trained CSDF checkpoint in `ckpt/csdf_gpt-neo-2.7B_500_lr1e-4_ep2_g1-0.3_g2-0.5_w0.3/` (~28 MB), trained on 500 GPT-3.5-polished sample pairs (`data/ai_detection_500_polish.raw_data.json`).

### Evaluate Across All Four Tasks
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

## Step 5: Reproduce Baselines

### 1. ImBD Baseline
```bash
# Train ImBD
bash scripts/baselines/train_spo.sh

# Evaluate ImBD
bash scripts/baselines/eval_spo.sh all

# Multilingual ImBD
bash scripts/baselines/train_spo.sh multilang
```

### 2. Likelihood, Entropy, LogRank, LRR, NPR, DNA-GPT, DetectGPT, Fast-DetectGPT
```bash
bash scripts/baselines/eval_other_models_polish.sh
bash scripts/baselines/eval_other_models_rewrite.sh
bash scripts/baselines/eval_other_models_expand.sh
bash scripts/baselines/eval_other_models_generation.sh
```

### 3. RoBERTa-base / RoBERTa-large
```bash
bash scripts/baselines/eval_supervised.sh
```

### 4. Data Generation
```bash
bash scripts/setup/build_data.sh
```
---

## Citation

If you find this work useful in your research, please consider citing our paper:

```bibtex
@misc{luo2026howcontentstyledualviewframework,
      title={What and How: A Content-Style Dual-View Framework for Machine-Revised Text Detection}, 
      author={Zhe Luo and Di Wu and Xuezheng Liu and Chunyu Guo and Guocong Quan},
      year={2026},
      eprint={2612.14875},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2612.14875}, 
}
```

## Acknowledgments & License

This codebase builds upon [ImBD](https://github.com/Jiaqi-Chen-00/ImBD) and [Fast-DetectGPT](https://github.com/baoguangsheng/fast-detect-gpt). This project is released under the Apache-2.0 License. See [LICENSE](LICENSE) for details.
