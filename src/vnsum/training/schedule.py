"""Learning-rate schedule of "Attention Is All You Need"."""

from __future__ import annotations

from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR


def noam_lr(step: int, d_model: int, warmup_steps: int) -> float:
    """Grows linearly during warmup, then decays with 1/sqrt(step)."""
    step = max(step, 1)
    return d_model**-0.5 * min(step**-0.5, step * warmup_steps**-1.5)


def noam_scheduler(optimizer: Optimizer, d_model: int, warmup_steps: int) -> LambdaLR:
    """The optimizer must be created with lr=1.0; this schedule gives the actual rate."""
    return LambdaLR(optimizer, lambda step: noam_lr(step, d_model, warmup_steps))
