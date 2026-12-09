"""Hierarchical Content Modeling (HCM) — Paper Section 3.3.

Extracts multi-granularity content representations from backbone final-layer
hidden states using a compact projection followed by progressively expanding
context scopes:
  - Local scope: sliding-window self-attention (window_size=8, 50% overlap, overlap-add)
  - Mid-range scope: sliding-window self-attention (window_size=32, 50% overlap, overlap-add)
  - Global scope: full-sequence self-attention + mean pooling
followed by cross-scale self-attention fusion and a lightweight classification head.
"""

import math
from typing import Dict, Tuple

import torch
from torch import nn
import torch.nn.functional as F


class WindowedSelfAttention(nn.Module):
    """Sliding-window multi-head self-attention with overlap-add coverage."""

    def __init__(self, embed_dim: int, num_heads: int = 8, window_size: int = 8):
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})")
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.head_dim = embed_dim // num_heads

        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.pos_embedding = nn.Parameter(torch.randn(window_size, embed_dim) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, embed_dim = x.shape
        step_size = max(1, self.window_size // 2)

        acc = torch.zeros_like(x)
        counts = torch.zeros(batch_size, seq_len, 1, device=x.device, dtype=x.dtype)

        for start in range(0, seq_len, step_size):
            end = min(start + self.window_size, seq_len)
            valid_len = end - start
            window = x[:, start:end, :] + self.pos_embedding[:valid_len].unsqueeze(0)

            q = self.q_proj(window).view(batch_size, valid_len, self.num_heads, self.head_dim).transpose(1, 2)
            k = self.k_proj(window).view(batch_size, valid_len, self.num_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(window).view(batch_size, valid_len, self.num_heads, self.head_dim).transpose(1, 2)

            attn_weights = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            attn_weights = F.softmax(attn_weights, dim=-1)
            attn_out = torch.matmul(attn_weights, v)
            attn_out = attn_out.transpose(1, 2).contiguous().view(batch_size, valid_len, embed_dim)
            window_feat = self.out_proj(attn_out)

            acc[:, start:end, :] = acc[:, start:end, :] + window_feat
            counts[:, start:end, :] = counts[:, start:end, :] + 1.0

            if end == seq_len:
                break

        return acc / counts.clamp(min=1.0)


class GlobalSelfAttention(nn.Module):
    """Full-sequence multi-head self-attention with global mean pooling."""

    def __init__(self, embed_dim: int, num_heads: int = 8):
        super().__init__()
        self.attention = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn_out, _ = self.attention(x, x, x, need_weights=False)
        return attn_out.mean(dim=1, keepdim=True)


class CrossScaleFusion(nn.Module):
    """Cross-scale self-attention fusion (Paper Eq. 4)."""

    def __init__(self, embed_dim: int):
        super().__init__()
        self.embed_dim = embed_dim

        self.local_proj = nn.Linear(embed_dim, embed_dim)
        self.mid_proj = nn.Linear(embed_dim, embed_dim)
        self.global_proj = nn.Linear(embed_dim, embed_dim)

        self.cross_scale_attn = nn.MultiheadAttention(embed_dim, num_heads=4, batch_first=True)
        self.scale_weight_net = nn.Sequential(
            nn.Linear(embed_dim * 3, 64),
            nn.ReLU(),
            nn.Linear(64, 3),
            nn.Softmax(dim=-1),
        )

    def forward(
        self,
        local_seq: torch.Tensor,
        mid_seq: torch.Tensor,
        global_seq: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        local_repr = self.local_proj(local_seq.mean(dim=1))
        mid_repr = self.mid_proj(mid_seq.mean(dim=1))
        global_repr = self.global_proj(global_seq.squeeze(1))

        scale_tokens = torch.stack([local_repr, mid_repr, global_repr], dim=1)  # [B, 3, d]
        fused_tokens, _ = self.cross_scale_attn(scale_tokens, scale_tokens, scale_tokens, need_weights=False)

        weights = self.scale_weight_net(torch.cat([local_repr, mid_repr, global_repr], dim=-1))  # [B, 3]
        w_local = fused_tokens[:, 0, :] * weights[:, 0:1]
        w_mid = fused_tokens[:, 1, :] * weights[:, 1:2]
        w_global = fused_tokens[:, 2, :] * weights[:, 2:3]
        fused_feat = (w_local + w_mid + w_global) / 3.0
        return {"local": w_local, "mid": w_mid, "global": w_global, "fused": fused_feat}


class FusionClassifier(nn.Module):
    """Additive multi-granularity content classifier (Paper Section 3.3)."""

    def __init__(self, embed_dim: int):
        super().__init__()
        self.embed_dim = embed_dim
        self.classifier = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 1),
        )

    def forward(self, scale_features: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        feats = [
            scale_features["local"],
            scale_features["mid"],
            scale_features["global"],
            scale_features["fused"],
        ]
        batch_size = feats[0].size(0)
        uniform_w = torch.full((batch_size, 4), 0.25, device=feats[0].device)
        return self.classifier(sum(feats)), uniform_w


class HierarchicalContentModel(nn.Module):
    """Complete HCM branch: input projection -> 3 progressive scopes -> cross-scale fusion -> classifier."""

    def __init__(
        self,
        hidden_dim: int,
        embed_dim: int = 256,
        num_heads: int = 8,
        local_window: int = 8,
        mid_window: int = 32,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.embed_dim = embed_dim

        self.input_proj = nn.Sequential(
            nn.Linear(hidden_dim, embed_dim),
            nn.LayerNorm(embed_dim),
        )
        self.local_attn = WindowedSelfAttention(embed_dim, num_heads, window_size=local_window)
        self.mid_attn = WindowedSelfAttention(embed_dim, num_heads, window_size=mid_window)
        self.global_attn = GlobalSelfAttention(embed_dim, num_heads)
        self.cross_scale_fusion = CrossScaleFusion(embed_dim)
        self.classifier = FusionClassifier(embed_dim)

    def extract_features(self, hidden_states: torch.Tensor) -> Dict[str, torch.Tensor]:
        proj = self.input_proj(hidden_states)
        local_seq = self.local_attn(proj)
        mid_seq = self.mid_attn(proj)
        global_seq = self.global_attn(proj)
        return self.cross_scale_fusion(local_seq, mid_seq, global_seq)

    def forward(self, hidden_states: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        scale_features = self.extract_features(hidden_states)
        logits, attn_weights = self.classifier(scale_features)
        return logits, attn_weights, scale_features
