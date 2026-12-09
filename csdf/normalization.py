"""Score normalization for style curvature d(x) — Paper Section 3.6 (Eq. 12)."""

from typing import Dict, List, Optional

import numpy as np
from sklearn.metrics import roc_curve
import torch


class ScoreNormalizer:
    """Normalizes unbounded style curvature d(x) to [0, 1] centered at training threshold t*.

    Supported modes:
      - 'sigmoid':          sigma((d(x) - t*) / T), where T is derived from training stats
                            ('unit' -> 1.0, 'std' -> std(d_train), 'half_range' -> (max-min)/2)
      - 'piecewise_linear': linear mapping [min, t*] -> [0, 0.5], [t*, max] -> [0.5, 1.0]
    """

    def __init__(self, mode: str = "sigmoid", temp_mode: str = "std"):
        if mode not in ("sigmoid", "piecewise_linear"):
            raise ValueError(f"Unsupported normalization mode: {mode}")
        if temp_mode not in ("unit", "std", "half_range"):
            raise ValueError(f"Unsupported temp_mode: {temp_mode}")
        self.mode = mode
        self.temp_mode = temp_mode
        self.spo_min: Optional[float] = None
        self.spo_max: Optional[float] = None
        self.spo_std: Optional[float] = None
        self.optimal_threshold: Optional[float] = None
        self.temperature: float = 1.0
        self.fitted: bool = False

    def fit(self, human_scores: List[float], ai_scores: List[float]) -> None:
        all_scores = np.asarray(human_scores + ai_scores, dtype=np.float64)
        y_true = np.asarray([0] * len(human_scores) + [1] * len(ai_scores), dtype=np.int64)

        self.spo_min = float(all_scores.min())
        self.spo_max = float(all_scores.max())
        self.spo_std = float(max(all_scores.std(), 1e-6))

        fpr, tpr, thresholds = roc_curve(y_true, all_scores)
        optimal_idx = int(np.argmax(tpr - fpr))
        self.optimal_threshold = float(thresholds[optimal_idx])

        if self.temp_mode == "unit":
            self.temperature = 1.0
        elif self.temp_mode == "std":
            self.temperature = self.spo_std
        elif self.temp_mode == "half_range":
            self.temperature = max((self.spo_max - self.spo_min) / 2.0, 1e-6)

        self.fitted = True

    def transform(self, score: torch.Tensor) -> torch.Tensor:
        if not self.fitted:
            return score
        if not isinstance(score, torch.Tensor):
            score = torch.tensor(score, dtype=torch.float32)

        if self.mode == "sigmoid":
            return torch.sigmoid((score - self.optimal_threshold) / self.temperature)

        below_range = max(self.optimal_threshold - self.spo_min, 1e-8)
        above_range = max(self.spo_max - self.optimal_threshold, 1e-8)
        out = torch.where(
            score <= self.optimal_threshold,
            0.5 * (score - self.spo_min) / below_range,
            0.5 + 0.5 * (score - self.optimal_threshold) / above_range,
        )
        return out.clamp(0.0, 1.0)

    def state_dict(self) -> Dict:
        return {
            "mode": self.mode,
            "temp_mode": self.temp_mode,
            "spo_min": self.spo_min,
            "spo_max": self.spo_max,
            "spo_std": self.spo_std,
            "optimal_threshold": self.optimal_threshold,
            "temperature": self.temperature,
            "fitted": self.fitted,
        }

    def load_state_dict(self, state: Dict) -> None:
        self.mode = state.get("mode", self.mode)
        self.temp_mode = state.get("temp_mode", self.temp_mode)
        self.spo_min = state.get("spo_min")
        self.spo_max = state.get("spo_max")
        self.spo_std = state.get("spo_std")
        self.optimal_threshold = state.get("optimal_threshold")
        self.temperature = float(state.get("temperature", 1.0))
        self.fitted = bool(state.get("fitted", False))
