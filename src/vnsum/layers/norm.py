"""Normalisation layers and the pre-norm residual connection."""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import Tensor, nn


class LayerNorm(nn.Module):
    """Centre and scale each token vector, then apply a learned gain and bias."""

    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.gain = nn.Parameter(torch.ones(d_model))
        self.bias = nn.Parameter(torch.zeros(d_model))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        x32 = x.float()  # the variance can overflow in float16
        mean = x32.mean(dim=-1, keepdim=True)
        var = x32.var(dim=-1, keepdim=True, unbiased=False)
        return ((x32 - mean) / (var + self.eps).sqrt()).to(x.dtype) * self.gain + self.bias


class RMSNorm(nn.Module):
    """LayerNorm without centring and without bias."""

    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.gain = nn.Parameter(torch.ones(d_model))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        rms = (x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps).sqrt()
        return x / rms.to(x.dtype) * self.gain


class PreNormResidual(nn.Module):
    """x + dropout(sublayer(norm(x)))"""

    def __init__(self, norm: nn.Module, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm = norm
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor, sublayer: Callable[[Tensor], Tensor]) -> Tensor:
        return x + self.dropout(sublayer(self.norm(x)))
