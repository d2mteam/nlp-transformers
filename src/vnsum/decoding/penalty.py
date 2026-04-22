"""GTF-Penalty: a repetition penalty that depends on how rare a token is.

After a token v has been generated c_v times, its logit is lowered by

    c_v * alpha * (1 - log(count_v) / log(count_max))  +  base        (if c_v > 0)

``count_v`` is the frequency of v in the training data. Rare tokens such as names are
punished hard when they repeat; common function words are not, which keeps the text fluent.
"""

from __future__ import annotations

import torch
from torch import Tensor


class GTFPenalty:
    def __init__(self, token_counts: Tensor, freq_penalty: float, base_penalty: float) -> None:
        counts = token_counts.clamp(min=1).float()
        self.weights = freq_penalty * (1.0 - counts.log() / counts.max().log())
        self.base_penalty = base_penalty

    def start(self, batch_size: int, device: torch.device) -> PenaltyState:
        return PenaltyState(self.weights.to(device), self.base_penalty, batch_size)


class PenaltyState:
    """Counts what each row of one batch has generated so far."""

    def __init__(self, weights: Tensor, base_penalty: float, batch_size: int) -> None:
        self.weights = weights
        self.base_penalty = base_penalty
        self.generated = torch.zeros(batch_size, weights.numel(), device=weights.device)

    def apply(self, logits: Tensor) -> Tensor:
        seen = (self.generated > 0).float()
        return logits - self.generated * self.weights - seen * self.base_penalty

    def update(self, tokens: Tensor, active: Tensor) -> None:
        """Record one new token per row, skipping rows that are already finished."""
        self.generated.scatter_add_(1, tokens[:, None], active[:, None].float())
