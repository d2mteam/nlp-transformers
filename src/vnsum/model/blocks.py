"""Encoder and decoder layers. ``config.block`` picks the classic or the modern parts."""

from __future__ import annotations

from dataclasses import dataclass, field

from torch import Tensor, nn

from vnsum.config import ModelConfig
from vnsum.layers.attention import KVCache, MultiHeadAttention
from vnsum.layers.feedforward import FeedForward, SwiGLU
from vnsum.layers.norm import LayerNorm, PreNormResidual, RMSNorm


def _attention(config: ModelConfig, cross: bool = False) -> MultiHeadAttention:
    use_rope = config.block == "modern" and not cross
    return MultiHeadAttention(config.d_model, config.num_heads, config.dropout, use_rope)


def _feed_forward(config: ModelConfig, d_ff: int | None = None) -> nn.Module:
    d_ff = d_ff or config.d_ff
    if config.block == "modern":
        return SwiGLU(config.d_model, d_ff)
    return FeedForward(config.d_model, d_ff, config.dropout)


def _residual(config: ModelConfig) -> PreNormResidual:
    norm = RMSNorm if config.block == "modern" else LayerNorm
    return PreNormResidual(norm(config.d_model), config.dropout)


class EncoderLayer(nn.Module):
    """Self-attention, then a feed-forward network."""

    def __init__(self, config: ModelConfig, d_ff: int | None = None) -> None:
        super().__init__()
        self.self_attn = _attention(config)
        self.feed_forward = _feed_forward(config, d_ff)
        self.self_attn_residual = _residual(config)
        self.feed_forward_residual = _residual(config)

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        x = self.self_attn_residual(x, lambda h: self.self_attn(h, mask=mask))
        return self.feed_forward_residual(x, self.feed_forward)


@dataclass
class DecoderLayerCache:
    self_attn: KVCache = field(default_factory=KVCache)
    cross_attn: KVCache = field(default_factory=KVCache)


class DecoderLayer(nn.Module):
    """Masked self-attention, cross-attention over the encoder output, feed-forward."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.self_attn = _attention(config)
        self.cross_attn = _attention(config, cross=True)
        self.feed_forward = _feed_forward(config)
        self.self_attn_residual = _residual(config)
        self.cross_attn_residual = _residual(config)
        self.feed_forward_residual = _residual(config)

    def forward(
        self,
        x: Tensor,
        memory: Tensor,
        memory_mask: Tensor,
        target_mask: Tensor | None = None,
        cache: DecoderLayerCache | None = None,
    ) -> Tensor:
        self_cache = cache.self_attn if cache else None
        cross_cache = cache.cross_attn if cache else None
        x = self.self_attn_residual(
            x, lambda h: self.self_attn(h, mask=target_mask, cache=self_cache)
        )
        x = self.cross_attn_residual(
            x, lambda h: self.cross_attn(h, memory, mask=memory_mask, cache=cross_cache)
        )
        return self.feed_forward_residual(x, self.feed_forward)
