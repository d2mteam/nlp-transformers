"""Position information: fixed sinusoids (classic) and rotary embeddings (modern)."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn


def _inverse_frequencies(dim: int) -> Tensor:
    return torch.exp(torch.arange(0, dim, 2) * (-math.log(10_000.0) / dim))


class SinusoidalPositionalEncoding(nn.Module):
    """Adds sin/cos waves of different frequencies to the token embeddings."""

    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 2048) -> None:
        super().__init__()
        angles = torch.arange(max_len)[:, None] * _inverse_frequencies(d_model)
        table = torch.zeros(max_len, d_model)
        table[:, 0::2] = angles.sin()
        table[:, 1::2] = angles.cos()
        self.register_buffer("table", table, persistent=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor, offset: int = 0) -> Tensor:
        return self.dropout(x + self.table[offset : offset + x.size(1)])


class RotaryEmbedding(nn.Module):
    """RoPE: rotates queries and keys so their dot product depends on relative distance."""

    def __init__(self, head_dim: int, max_len: int = 2048) -> None:
        super().__init__()
        angles = torch.arange(max_len)[:, None] * _inverse_frequencies(head_dim)
        angles = torch.cat([angles, angles], dim=-1)
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    def forward(self, x: Tensor, offset: int = 0) -> Tensor:
        """Rotate ``x`` of shape (B, heads, T, head_dim); its first position is ``offset``."""
        cos = self.cos[offset : offset + x.size(-2)].to(x.dtype)
        sin = self.sin[offset : offset + x.size(-2)].to(x.dtype)
        left, right = x.chunk(2, dim=-1)
        return x * cos + torch.cat([-right, left], dim=-1) * sin
