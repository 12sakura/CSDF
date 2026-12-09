"""Content Preference Perception (CPP) — Paper Section 3.4 (Eq. 6-7).

Contrastive representation loss operating on the three hierarchical scopes
S = {local, mid, global}:
  - Intra-level loss: enforces a minimum L2 margin m between HWT and MRT at the same scope.
  - Inter-level loss:
      (1) penalizes excessive cosine similarity (> beta) between different scopes of the same text;
      (2) enforces a minimum L2 margin m between HWT and MRT across all scope pairs.
"""

from typing import Dict, Tuple

import torch
from torch import nn
import torch.nn.functional as F


SCOPES = ("local", "mid", "global")


class ContentPreferenceLoss(nn.Module):
    """Paper-faithful CPP loss."""

    def __init__(
        self,
        margin: float = 0.5,
        cos_threshold: float = 0.5,
    ):
        super().__init__()
        self.margin = margin
        self.cos_threshold = cos_threshold

    def forward(
        self,
        human_features: Dict[str, torch.Tensor],
        ai_features: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        def unit(x: torch.Tensor) -> torch.Tensor:
            return F.normalize(x, p=2, dim=-1)

        # Eq. (6): Intra-level L2 margin loss
        intra_terms = []
        for s in SCOPES:
            dist = torch.norm(unit(ai_features[s]) - unit(human_features[s]), p=2, dim=-1)
            intra_terms.append(torch.clamp(self.margin - dist, min=0.0).pow(2).mean())
        intra_loss = torch.stack(intra_terms).mean()

        # Eq. (7): Inter-level loss = intra-text cosine penalty + cross-level L2 margin
        cos_terms = []
        for feats in (human_features, ai_features):
            for i in range(len(SCOPES)):
                for j in range(i + 1, len(SCOPES)):
                    cos_sim = torch.sum(unit(feats[SCOPES[i]]) * unit(feats[SCOPES[j]]), dim=-1)
                    cos_terms.append(torch.clamp(cos_sim - self.cos_threshold, min=0.0).pow(2).mean())

        cross_terms = []
        for i in range(len(SCOPES)):
            for j in range(len(SCOPES)):
                dist = torch.norm(unit(ai_features[SCOPES[i]]) - unit(human_features[SCOPES[j]]), p=2, dim=-1)
                cross_terms.append(torch.clamp(self.margin - dist, min=0.0).pow(2).mean())

        inter_cos_loss = torch.stack(cos_terms).mean()
        inter_margin_loss = torch.stack(cross_terms).mean()
        inter_loss = inter_cos_loss + inter_margin_loss

        total = intra_loss + inter_loss

        components = {
            "intra": intra_loss.detach(),
            "inter_cos": inter_cos_loss.detach(),
            "inter_margin": inter_margin_loss.detach(),
            "inter": inter_loss.detach(),
            "total": total.detach(),
        }
        return total, components
