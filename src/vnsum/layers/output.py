"""Output head that scores the vocabulary by angle instead of by dot product."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class HypersphereHead(nn.Module):
    """logits = gamma * cos(x, W), with a learned temperature gamma.

    Called HyperSphereNorm / HyperSphereLinear in the report. Logits are also clamped to
    +-MAX_LOGIT, so gamma has no further effect once it is above that value.
    """

    MAX_LOGIT = 11.0

    def __init__(self, d_model: int, vocab_size: int, initial_gamma: float = 10.0) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(vocab_size, d_model))
        nn.init.xavier_uniform_(self.weight)
        self.gamma = nn.Parameter(torch.tensor(initial_gamma))

    def forward(self, x: Tensor) -> Tensor:
        cosine = F.linear(F.normalize(x, dim=-1), F.normalize(self.weight, dim=-1))
        return (cosine * self.gamma.clamp(0.1, 50.0)).clamp(-self.MAX_LOGIT, self.MAX_LOGIT)
