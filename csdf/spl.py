"""Style Preference Learning (SPL) — Paper Section 3.5 (Eq. 8-11)."""

from typing import Optional, Tuple

import torch
import torch.nn.functional as F


def compute_sampling_discrepancy(
    logits_ref: torch.Tensor,
    logits_score: torch.Tensor,
    labels: torch.Tensor,
    eps: float = 1e-8,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Analytic conditional probability curvature d(x) (Paper Eq. 11) and sum log-prob L(x) (Eq. 9).

    Computes the exact expectation and variance of log p_score under p_ref over the vocabulary.
    """
    if logits_ref.size(-1) != logits_score.size(-1):
        vocab_size = min(logits_ref.size(-1), logits_score.size(-1))
        logits_ref = logits_ref[:, :, :vocab_size]
        logits_score = logits_score[:, :, :vocab_size]

    if labels.ndim == logits_score.ndim - 1:
        labels = labels.unsqueeze(-1)

    lprobs_score = torch.log_softmax(logits_score.float(), dim=-1)
    probs_ref = torch.softmax(logits_ref.float(), dim=-1)

    log_likelihood = lprobs_score.gather(dim=-1, index=labels).squeeze(-1)  # [B, T]
    mean_ref = (probs_ref * lprobs_score).sum(dim=-1)                       # [B, T]
    var_ref = (probs_ref * lprobs_score.square()).sum(dim=-1) - mean_ref.square()

    total_log_prob = log_likelihood.sum(dim=-1)
    numerator = total_log_prob - mean_ref.sum(dim=-1)
    var_sum = var_ref.sum(dim=-1).clamp(min=eps)
    discrepancy = numerator / torch.sqrt(var_sum)

    return discrepancy, total_log_prob


def compute_spl_loss(
    ai_logprob: torch.Tensor,
    human_logprob: torch.Tensor,
    alpha: float = 0.05,
    ref_ai_logprob: Optional[torch.Tensor] = None,
    ref_human_logprob: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Style preference learning loss.

    When ref_*_logprob are None (Paper Eq. 10):
        L_spl = -E[ log sigma( alpha * (L(x_M) - L(x_H)) ) ]
    When ref_*_logprob are provided (reference-anchored DPO/SPO variant):
        L_spl = -E[ log sigma( alpha * ((L(x_M) - L_ref(x_M)) - (L(x_H) - L_ref(x_H))) ) ]
    """
    if ref_ai_logprob is not None and ref_human_logprob is not None:
        margin = (ai_logprob - ref_ai_logprob) - (human_logprob - ref_human_logprob)
    else:
        margin = ai_logprob - human_logprob
    return -F.logsigmoid(alpha * margin).mean()
