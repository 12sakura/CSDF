"""
Evaluate a trained CSDF checkpoint on one or more datasets and save per-sample
branch scores (style_raw, style_norm, content) plus summary AUROCs.

Usage:
  python csdf/eval.py \
      --ckpt ./ckpt/csdf_gpt-neo-2.7B_500_lr1e-4_ep2_g1-0.3_g2-0.5_w0.3 \
      --out ./results/eval_polish \
      --datasets data/polish/gpt-4o/xsum_polish_gpt-4o.raw_data.json ...
"""
import argparse
import json
import os
import random
import sys

import numpy as np
from sklearn.metrics import roc_auc_score
import torch
import tqdm
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from csdf.dataset import CustomDataset_rewrite  # noqa: E402
from csdf.model import CSDFModel  # noqa: E402


def to_float(x) -> float:
    if isinstance(x, torch.Tensor):
        return float(x.detach().float().cpu().reshape(-1)[0])
    return float(x)


def main():
    parser = argparse.ArgumentParser(description="Evaluate CSDF checkpoint and dump branch scores.")
    parser.add_argument("--ckpt", required=True, help="Path to CSDF checkpoint directory")
    parser.add_argument("--out", required=True, help="Output directory for score JSON files")
    parser.add_argument("--datasets", nargs="+", required=True, help="Evaluation dataset JSON paths")
    parser.add_argument("--omega", type=float, default=None, help="Override view-fusion weight omega (default: from config)")
    parser.add_argument("--cache_dir", default="./models", help="HuggingFace cache directory")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    print(f"[eval] GPU: {torch.cuda.get_device_name(0)}")
    cfg_path = os.path.join(args.ckpt, "config.json")
    cfg = json.load(open(cfg_path, "r", encoding="utf-8")) if os.path.exists(cfg_path) else {}
    omega = args.omega if args.omega is not None else cfg.get("omega", 0.3)

    model = CSDFModel(
        base_model_name=cfg.get("base_model_name", "gpt-neo-2.7B"),
        cache_dir=args.cache_dir,
        alpha=cfg.get("alpha", 0.05),
        gamma1=cfg.get("gamma1", 0.3),
        gamma2=cfg.get("gamma2", 0.5),
        omega=omega,
        local_window=cfg.get("local_window", 8),
        mid_window=cfg.get("mid_window", 32),
        hcm_dim=cfg.get("hcm_dim", 256),
        cpp_margin=cfg.get("cpp_margin", 0.5),
        cpp_beta=cfg.get("cpp_beta", 0.5),
        spl_use_ref=False,
        norm_mode=cfg.get("normalizer", {}).get("mode", "sigmoid"),
        norm_temp_mode=cfg.get("normalizer", {}).get("temp_mode", "std"),
    )
    model.from_pretrained(args.ckpt)
    model.to("cuda")
    model.eval()

    if not model.spo_stats_collected:
        raise RuntimeError(f"Checkpoint {args.ckpt} is missing training-set normalizer statistics.")

    for path in args.datasets:
        name = os.path.basename(path).split("_")[0]
        out_dir = os.path.join(args.out, os.path.basename(os.path.dirname(path)))
        os.makedirs(out_dir, exist_ok=True)
        loader = DataLoader(CustomDataset_rewrite(data_json_dir=path), batch_size=1, shuffle=False)
        rec = {k: [] for k in ["style_raw_h", "style_raw_m", "style_norm_h", "style_norm_m", "content_h", "content_m"]}
        with torch.no_grad():
            for batch in tqdm.tqdm(loader, desc=f"[eval] {name}"):
                out = model(batch)
                raw_h, raw_m = out["raw_crit"]
                rec["style_raw_h"].append(to_float(raw_h))
                rec["style_raw_m"].append(to_float(raw_m))
                rec["style_norm_h"].append(to_float(model.normalize_spo_score(raw_h)))
                rec["style_norm_m"].append(to_float(model.normalize_spo_score(raw_m)))
                if "classifier_scores" in out:
                    rec["content_h"].append(to_float(out["classifier_scores"]["original_prob"]))
                    rec["content_m"].append(to_float(out["classifier_scores"]["sampled_prob"]))

        if rec["content_h"]:
            h_scores = [omega * s + (1.0 - omega) * c for s, c in zip(rec["style_norm_h"], rec["content_h"])]
            m_scores = [omega * s + (1.0 - omega) * c for s, c in zip(rec["style_norm_m"], rec["content_m"])]
        else:
            rec["content_h"] = rec["content_m"] = None
            h_scores, m_scores = rec["style_norm_h"], rec["style_norm_m"]

        auroc = float(roc_auc_score([0] * len(h_scores) + [1] * len(m_scores), h_scores + m_scores))
        rec.update(
            dataset=path,
            ckpt=args.ckpt,
            omega=omega,
            auroc=auroc,
            n=len(rec["style_raw_h"]),
            stats=dict(
                spo_min=float(model.spo_min),
                spo_max=float(model.spo_max),
                threshold=float(model.optimal_threshold),
            ),
        )
        with open(os.path.join(out_dir, f"{name}.json"), "w", encoding="utf-8") as f:
            json.dump(rec, f, indent=2)
        print(f"[eval] {os.path.basename(os.path.dirname(path))}/{name}: AUROC={auroc:.4f} (n={rec['n']})")


if __name__ == "__main__":
    main()
