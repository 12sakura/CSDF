import argparse
import os
import random
import sys

import numpy as np
import torch
from torch.utils.data import Subset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from csdf.dataset import CustomDataset_rewrite  # noqa: E402
from csdf.engine import run  # noqa: E402
from csdf.model import CSDFModel  # noqa: E402


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and evaluate CSDF (Content-Style Dual-View Framework).")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--beta", type=float, default=0.05, help="SPL temperature scaling alpha")
    parser.add_argument("-a", type=int, default=1, help="Gradient accumulation steps")
    parser.add_argument("--task_name", type=str, default="csdf_500", help="Experiment name")
    parser.add_argument("--epochs", type=int, default=2, help="Number of fine-tuning epochs")
    parser.add_argument("--val_freq", type=int, default=1, help="Validation frequency (epochs)")
    parser.add_argument("-ebt", action="store_true", help="Evaluate before fine-tuning")
    parser.add_argument("--datanum", type=int, default=500, help="Number of training sample pairs")
    parser.add_argument("--eval_only", action="store_true", help="Run evaluation only")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--from_pretrained", type=str, default=None, help="Path to pretrained CSDF checkpoint")
    parser.add_argument("--train_dataset", type=str, default="./data/ai_detection_500_polish.raw_data.json")
    parser.add_argument("--eval_dataset", type=str, default="./data/polish/gpt-4o/xsum_polish_gpt-4o.raw_data.json")
    parser.add_argument("--output_file", type=str, default="./results/csdf")
    parser.add_argument("--base_model", type=str, default="gpt-neo-2.7B")
    parser.add_argument("--cache_dir", type=str, default="./models")
    parser.add_argument("--ckpt_dir", type=str, default=None, help="Checkpoint output directory")

    # CSDF hyperparameters
    parser.add_argument("--eval_fusion_alpha", type=float, default=0.3, help="View-fusion weight omega for style view")
    parser.add_argument("--local_window", type=int, default=8, help="HCM local attention window size")
    parser.add_argument("--mid_window", type=int, default=32, help="HCM mid-range attention window size")
    parser.add_argument("--gamma1", type=float, default=0.3, help="Weight for HCM classification loss")
    parser.add_argument("--gamma2", type=float, default=0.5, help="Weight for CPP contrastive loss")
    parser.add_argument("--cpp_margin", type=float, default=0.5, help="CPP L2 margin m")
    parser.add_argument("--cpp_beta", type=float, default=0.5, help="CPP cosine similarity threshold beta")
    parser.add_argument("--norm_mode", type=str, default="sigmoid", choices=["sigmoid", "piecewise_linear"])
    parser.add_argument("--norm_temp_mode", type=str, default="std", choices=["unit", "std", "half_range"])
    parser.add_argument("--max_grad_norm", type=float, default=1.0, help="Gradient clipping max norm")

    args = parser.parse_args()
    set_seed(args.seed)
    print(f"Running CSDF with args: {args}")

    model = CSDFModel(
        base_model_name=args.base_model,
        cache_dir=args.cache_dir,
        alpha=args.beta,
        gamma1=args.gamma1,
        gamma2=args.gamma2,
        omega=args.eval_fusion_alpha,
        local_window=args.local_window,
        mid_window=args.mid_window,
        cpp_margin=args.cpp_margin,
        cpp_beta=args.cpp_beta,
        spl_use_ref=True,
        norm_mode=args.norm_mode,
        norm_temp_mode=args.norm_temp_mode,
    )

    if args.from_pretrained:
        print(f"Loading checkpoint from {args.from_pretrained}...")
        model.from_pretrained(args.from_pretrained)

    train_data = CustomDataset_rewrite(data_json_dir=args.train_dataset)
    val_data = CustomDataset_rewrite(data_json_dir=args.eval_dataset)

    os.makedirs(args.output_file, exist_ok=True)
    subset_indices = torch.randperm(len(train_data))[: args.datanum]
    train_subset = Subset(train_data, subset_indices)
    print(f"Training set size: {len(train_subset)}")
    print(f"Validation set size: {len(val_data)}")

    ckpt_dir = args.ckpt_dir or f"./ckpt/{args.task_name}"

    run(
        model,
        [train_subset, val_data],
        DEVICE="cuda",
        ckpt_dir=ckpt_dir,
        args=args,
    )
