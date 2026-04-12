"""Multi-head attention with an optional key/value cache for step-by-step decoding."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from vnsum.layers.position import RotaryEmbedding


def scaled_dot_product_attention(
    query: Tensor, key: Tensor, value: Tensor, mask: Tensor | None, dropout: nn.Module
) -> Tensor:
    """softmax(Q K^T / sqrt(d_k)) V. Positions where ``mask`` is False are ignored."""
    scores = query @ key.transpose(-2, -1) / math.sqrt(query.size(-1))
    if mask is not None:
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
    return dropout(scores.softmax(dim=-1)) @ value


class KVCache:
    """Keys and values that one attention layer keeps between decoding steps."""

    def __init__(self) -> None:
        self.key: Tensor | None = None
        self.value: Tensor | None = None

    @property
    def length(self) -> int:
        return 0 if self.key is None else self.key.size(-2)

    def append(self, key: Tensor, value: Tensor) -> tuple[Tensor, Tensor]:
        if self.key is not None:
            key = torch.cat([self.key, key], dim=-2)
            value = torch.cat([self.value, value], dim=-2)
        self.key, self.value = key, value
        return key, value


class MultiHeadAttention(nn.Module):
    """Self-attention when ``context`` is None, cross-attention over ``context`` otherwise.

    Shapes: query (B, T, D), context (B, S, D), mask broadcastable to (B, heads, T, S).
    """

    def __init__(
        self, d_model: int, num_heads: int, dropout: float = 0.1, use_rope: bool = False
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.rope = RotaryEmbedding(self.head_dim) if use_rope else None

    def forward(
        self,
        query: Tensor,
        context: Tensor | None = None,
        mask: Tensor | None = None,
        cache: KVCache | None = None,
    ) -> Tensor:
        q = self._split_heads(self.q_proj(query))
        if context is None:
            k, v = self._project_kv(query)
            if self.rope is not None:
                # With a cache only the newest positions are in `query`; older keys were
                # rotated when they were added.
                offset = cache.length if cache is not None else 0
                q, k = self.rope(q, offset), self.rope(k, offset)
            if cache is not None:
                k, v = cache.append(k, v)
        elif cache is not None and cache.key is not None:
            k, v = cache.key, cache.value  # the encoder output never changes
        else:
            k, v = self._project_kv(context)
            if cache is not None:
                cache.append(k, v)

        out = scaled_dot_product_attention(q, k, v, mask, self.dropout)
        batch, _, length, _ = out.shape
        return self.out_proj(out.transpose(1, 2).reshape(batch, length, -1))

    def _project_kv(self, x: Tensor) -> tuple[Tensor, Tensor]:
        return self._split_heads(self.k_proj(x)), self._split_heads(self.v_proj(x))

    def _split_heads(self, x: Tensor) -> Tensor:
        batch, length, _ = x.shape
        return x.view(batch, length, self.num_heads, self.head_dim).transpose(1, 2)
