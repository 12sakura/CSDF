"""Paper-aligned CSDFModel — Content-Style Dual-View Framework with View-Specific LoRA."""

import json
import os
import time
from typing import Dict, List, Optional, Tuple

import torch
from torch import nn
import torch.nn.functional as F
from peft import LoraConfig, TaskType, get_peft_model
from peft.tuners.tuners_utils import BaseTunerLayer
from transformers import AutoModelForCausalLM, AutoTokenizer

from .cpp import ContentPreferenceLoss
from .hcm import HierarchicalContentModel
from .normalization import ScoreNormalizer
from .spl import compute_sampling_discrepancy, compute_spl_loss


MODEL_FULLNAMES = {
    "gpt-neo-2.7B": "EleutherAI/gpt-neo-2.7B",
    "gpt-j-6B": "EleutherAI/gpt-j-6B",
}


class CSDFModel(nn.Module):
    """Content-Style Dual-View Framework (CSDF) aligned with the AAAI 2027 paper.

    Uses a single shared frozen GPT-Neo-2.7B backbone with view-specific LoRA
    adapters ('style' and 'content') so the distribution-space style branch and
    representation-space content branch can be optimized without gradient interference.
    Disabling both adapters yields the exact frozen reference model for SPL.
    """

    def __init__(
        self,
        base_model_name: str = "gpt-neo-2.7B",
        cache_dir: str = "./models",
        alpha: float = 0.05,
        gamma1: float = 0.3,
        gamma2: float = 0.5,
        omega: float = 0.3,
        local_window: int = 8,
        mid_window: int = 32,
        hcm_dim: int = 256,
        cpp_margin: float = 0.5,
        cpp_beta: float = 0.5,
        spl_use_ref: bool = True,
        norm_mode: str = "sigmoid",
        norm_temp_mode: str = "std",
        device: Optional[str] = None,
    ):
        super().__init__()
        self.base_model_name = base_model_name
        self.alpha = alpha
        self.gamma1 = gamma1
        self.gamma2 = gamma2
        self.omega = omega
        self.use_multiscale = True
        self.use_contrastive_learning = True
        self.local_window = local_window
        self.mid_window = mid_window
        self.hcm_dim = hcm_dim
        self.cpp_margin = cpp_margin
        self.cpp_beta = cpp_beta
        self.spl_use_ref = spl_use_ref
        self.spl_loss_enabled = True
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        self.nan_fallback_count = 0
        self.normalizer = ScoreNormalizer(mode=norm_mode, temp_mode=norm_temp_mode)

        self.tokenizer = self._load_tokenizer(base_model_name, cache_dir)
        backbone = self._load_backbone(base_model_name, cache_dir)
        self.hidden_dim = int(backbone.config.hidden_size)

        peft_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            inference_mode=False,
            r=8,
            lora_alpha=32,
            lora_dropout=0.1,
        )
        backbone.config.use_cache = False
        self.scoring_model = get_peft_model(backbone, peft_config, adapter_name="style")
        self.scoring_model.add_adapter("content", peft_config)

        # Enable gradient checkpointing to prevent OOM on longer sequences (e.g., multilingual BPE)
        self.scoring_model.enable_input_require_grads()
        self.scoring_model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )

        # Ensure all LoRA adapter parameters remain trainable simultaneously
        for name, param in self.scoring_model.named_parameters():
            if "lora_" in name:
                param.requires_grad_(True)

        self.hcm = HierarchicalContentModel(
            hidden_dim=self.hidden_dim,
            embed_dim=hcm_dim,
            num_heads=8,
            local_window=local_window,
            mid_window=mid_window,
        )
        self.cpp_loss_fn = ContentPreferenceLoss(
            margin=cpp_margin,
            cos_threshold=cpp_beta,
        )

        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        print(f"[CSDF] trainable params: {trainable:,} || all params: {total:,} || trainable%: {100.0 * trainable / total:.4f}")

    def _set_adapter(self, adapter_name: Optional[str]) -> None:
        """Switch active LoRA adapter without mutating requires_grad flags."""
        for mod in self.scoring_model.modules():
            if isinstance(mod, BaseTunerLayer):
                if adapter_name is None:
                    mod._disable_adapters = True
                else:
                    mod._disable_adapters = False
                    mod._active_adapter = [adapter_name]

    # Compatibility properties for engine.py / dump_branch_scores.py
    @property
    def spo_stats_collected(self) -> bool:
        return self.normalizer.fitted

    @property
    def spo_min(self) -> Optional[float]:
        return self.normalizer.spo_min

    @property
    def spo_max(self) -> Optional[float]:
        return self.normalizer.spo_max

    @property
    def optimal_threshold(self) -> Optional[float]:
        return self.normalizer.optimal_threshold

    def update_spo_statistics(self, spo_scores_human: List[float], spo_scores_ai: List[float]) -> None:
        self.normalizer.fit(spo_scores_human, spo_scores_ai)
        print(
            f"[CSDF] Fitted score normalizer ({self.normalizer.mode}, T={self.normalizer.temperature:.4f}): "
            f"range=[{self.normalizer.spo_min:.4f}, {self.normalizer.spo_max:.4f}], "
            f"t*={self.normalizer.optimal_threshold:.4f}"
        )

    def normalize_spo_score(self, spo_score: torch.Tensor) -> torch.Tensor:
        return self.normalizer.transform(spo_score)

    def _load_tokenizer(self, model_name: str, cache_dir: str):
        fullname = MODEL_FULLNAMES.get(model_name, model_name)
        local_path = os.path.join(cache_dir, fullname.split("/")[-1])
        if os.path.exists(local_path):
            tokenizer = AutoTokenizer.from_pretrained(local_path, padding_side="right")
        else:
            tokenizer = AutoTokenizer.from_pretrained(fullname, cache_dir=cache_dir, padding_side="right")
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        return tokenizer

    def _load_backbone(self, model_name: str, cache_dir: str) -> nn.Module:
        model_fullname = MODEL_FULLNAMES.get(model_name, model_name)
        local_name = model_name.split("/")[1] if "/" in model_name else model_name
        local_path = os.path.join(cache_dir, local_name)
        print(f"Loading backbone {model_fullname}...")
        start = time.time()
        if os.path.exists(local_path):
            model = AutoModelForCausalLM.from_pretrained(local_path)
        else:
            model = AutoModelForCausalLM.from_pretrained(model_fullname, cache_dir=cache_dir)
        model.to(self.device)
        print(f"Loaded backbone in {time.time() - start:.2f}s")
        return model

    def _sanitize(self, tensor: torch.Tensor, neutral_value: float, name: str) -> torch.Tensor:
        if torch.isnan(tensor).any() or torch.isinf(tensor).any():
            self.nan_fallback_count += 1
            print(f"[CSDF][warn] Non-finite values in {name} (count={self.nan_fallback_count}); using neutral fallback {neutral_value}")
            return torch.nan_to_num(tensor, nan=neutral_value, posinf=neutral_value, neginf=neutral_value)
        return tensor

    def _forward_views(
        self,
        text: List[str],
        need_content: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        tokenized = self.tokenizer(
            text,
            return_tensors="pt",
            padding=True,
            return_token_type_ids=False,
        ).to(self.device)
        labels = tokenized.input_ids[:, 1:]

        # 1. Style view (distribution space) via 'style' LoRA
        self._set_adapter("style")
        if self.spl_loss_enabled:
            style_out = self.scoring_model(
                tokenized.input_ids,
                attention_mask=tokenized.attention_mask,
                output_hidden_states=False,
            )
            style_logits = style_out.logits[:, :-1, :]
            crit, logprob = compute_sampling_discrepancy(style_logits, style_logits, labels)
        else:
            with torch.no_grad():
                style_out = self.scoring_model(
                    tokenized.input_ids,
                    attention_mask=tokenized.attention_mask,
                    output_hidden_states=False,
                )
                style_logits = style_out.logits[:, :-1, :]
                crit, logprob = compute_sampling_discrepancy(style_logits, style_logits, labels)

        # 2. Frozen reference log-prob (only needed during training when spl_use_ref & spl_loss_enabled)
        ref_logprob = None
        if self.training and self.spl_loss_enabled and self.spl_use_ref:
            self._set_adapter(None)
            with torch.no_grad():
                ref_logits = self.scoring_model(
                    tokenized.input_ids,
                    attention_mask=tokenized.attention_mask,
                    output_hidden_states=False,
                ).logits[:, :-1, :]
                _, ref_logprob = compute_sampling_discrepancy(ref_logits, ref_logits, labels)

        # 3. Content view (representation space) via 'content' LoRA
        hidden = None
        if need_content:
            self._set_adapter("content")
            content_out = self.scoring_model(
                tokenized.input_ids,
                attention_mask=tokenized.attention_mask,
                output_hidden_states=True,
            )
            hidden = content_out.hidden_states[-1][:, :-1, :]

        return crit, logprob, hidden, ref_logprob

    def forward(self, text: Tuple[List[str], List[str]]) -> Dict:
        human_text, ai_text = text[0], text[1]
        need_content = self.use_multiscale

        human_crit, human_logprob, human_hidden, ref_human_logprob = self._forward_views(
            human_text, need_content=need_content
        )
        ai_crit, ai_logprob, ai_hidden, ref_ai_logprob = self._forward_views(
            ai_text, need_content=need_content
        )

        # Style Preference Learning loss (Paper Eq. 10)
        if self.spl_loss_enabled:
            spl_loss = compute_spl_loss(
                ai_logprob=ai_logprob,
                human_logprob=human_logprob,
                alpha=self.alpha,
                ref_ai_logprob=ref_ai_logprob,
                ref_human_logprob=ref_human_logprob,
            )
        else:
            spl_loss = human_crit.new_zeros(())

        neutral_d = self.normalizer.optimal_threshold if self.normalizer.fitted else 0.0
        human_crit = self._sanitize(human_crit, neutral_d, "human_crit")
        ai_crit = self._sanitize(ai_crit, neutral_d, "ai_crit")

        total_loss = spl_loss
        output: Dict = {
            "crit": [human_crit.detach(), human_crit, ai_crit.detach(), ai_crit],
            "loss": total_loss,
            "spl_loss": spl_loss.detach(),
            "raw_crit": [human_crit.detach().cpu(), ai_crit.detach().cpu()],
        }

        if self.use_multiscale:
            human_logits, human_attn, human_scales = self.hcm(human_hidden)
            ai_logits, ai_attn, ai_scales = self.hcm(ai_hidden)

            human_prob = self._sanitize(torch.sigmoid(human_logits).squeeze(-1), 0.5, "human_prob")
            ai_prob = self._sanitize(torch.sigmoid(ai_logits).squeeze(-1), 0.5, "ai_prob")

            norm_human = self._sanitize(self.normalize_spo_score(human_crit), 0.5, "norm_human")
            norm_ai = self._sanitize(self.normalize_spo_score(ai_crit), 0.5, "norm_ai")

            fused_human = self.omega * norm_human + (1.0 - self.omega) * human_prob
            fused_ai = self.omega * norm_ai + (1.0 - self.omega) * ai_prob

            output["crit"] = [human_crit.detach(), fused_human, ai_crit.detach(), fused_ai]
            output["classifier_scores"] = {
                "original_prob": human_prob.detach().cpu(),
                "sampled_prob": ai_prob.detach().cpu(),
            }
            output["attention_weights"] = {
                "original": human_attn.detach(),
                "sampled": ai_attn.detach(),
            }

            if self.training:
                bsz = human_logits.size(0)
                h_labels = torch.zeros(bsz, 1, device=self.device, dtype=human_logits.dtype)
                m_labels = torch.ones(bsz, 1, device=self.device, dtype=ai_logits.dtype)
                hcm_loss = 0.5 * (
                    F.binary_cross_entropy_with_logits(human_logits, h_labels)
                    + F.binary_cross_entropy_with_logits(ai_logits, m_labels)
                )
                total_loss = total_loss + self.gamma1 * hcm_loss
                output["classification_loss"] = hcm_loss.detach()

                if self.use_contrastive_learning:
                    cpp_loss, cpp_components = self.cpp_loss_fn(human_scales, ai_scales)
                    total_loss = total_loss + self.gamma2 * cpp_loss
                    output["contrastive_loss"] = cpp_loss.detach()
                    output["contrastive_components"] = cpp_components

                output["loss"] = total_loss

        return output

    def save_pretrained(self, save_directory: str) -> None:
        os.makedirs(save_directory, exist_ok=True)
        # Save only trainable LoRA + HCM weights (compact ~25MB instead of 10GB!)
        state = {
            k: v.detach().cpu()
            for k, v in self.state_dict().items()
            if ("lora_" in k) or k.startswith("hcm.")
        }
        torch.save(state, os.path.join(save_directory, "model.bin"))

        config = {
            "base_model_name": self.base_model_name,
            "alpha": self.alpha,
            "gamma1": self.gamma1,
            "gamma2": self.gamma2,
            "omega": self.omega,
            "local_window": self.local_window,
            "mid_window": self.mid_window,
            "hcm_dim": self.hcm_dim,
            "cpp_margin": self.cpp_margin,
            "cpp_beta": self.cpp_beta,
            "spl_use_ref": self.spl_use_ref,
            "normalizer": self.normalizer.state_dict(),
        }
        with open(os.path.join(save_directory, "config.json"), "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2)

    def from_pretrained(self, load_directory: str) -> None:
        if not os.path.exists(load_directory):
            raise ValueError(f"Directory {load_directory} does not exist.")
        state = torch.load(os.path.join(load_directory, "model.bin"), map_location="cpu", weights_only=True)
        missing, unexpected = self.load_state_dict(state, strict=False)
        trainable_missing = [k for k in missing if ("lora_" in k) or k.startswith("hcm.")]
        if trainable_missing or unexpected:
            raise RuntimeError(f"State dict mismatch: missing={trainable_missing}, unexpected={unexpected}")

        config_path = os.path.join(load_directory, "config.json")
        if os.path.exists(config_path):
            with open(config_path, "r", encoding="utf-8") as f:
                config = json.load(f)
            if "normalizer" in config:
                self.normalizer.load_state_dict(config["normalizer"])
            print(
                f"[CSDF] Loaded checkpoint from {load_directory} "
                f"(norm={self.normalizer.mode}, T={self.normalizer.temperature:.4f}, "
                f"t*={self.normalizer.optimal_threshold})"
            )
