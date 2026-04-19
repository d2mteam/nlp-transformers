"""The encoder-decoder model. One class covers all eight variants of the report."""

from __future__ import annotations

import math
from typing import NamedTuple

from torch import Tensor, nn

from vnsum.config import ModelConfig
from vnsum.layers.output import HypersphereHead
from vnsum.layers.position import SinusoidalPositionalEncoding
from vnsum.model.blocks import DecoderLayer, DecoderLayerCache, EncoderLayer
from vnsum.model.encoder_top import build_encoder_top


class EncoderOutput(NamedTuple):
    memory: Tensor  # (B, S, D), what the decoder attends to
    mask: Tensor  # (B, 1, 1, S)
    aux_loss: Tensor  # scalar, 0 when the variant has no auxiliary loss


class ModelOutput(NamedTuple):
    logits: Tensor  # (B, T, vocab)
    aux_loss: Tensor


class InputEmbedding(nn.Module):
    """Classic: scaled embedding + sinusoids. Modern: plain embedding, RoPE adds positions."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.tokens = nn.Embedding(config.vocab_size, config.d_model)
        self.positions = None
        if config.block == "classic":
            self.positions = SinusoidalPositionalEncoding(config.d_model, config.dropout)
        self.scale = math.sqrt(config.d_model)

    def forward(self, ids: Tensor, offset: int = 0) -> Tensor:
        x = self.tokens(ids)
        return x if self.positions is None else self.positions(x * self.scale, offset)


class Encoder(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.embedding = InputEmbedding(config)
        self.top = build_encoder_top(config)
        num_plain = config.num_encoder_layers - (self.top is not None)
        self.layers = nn.ModuleList(EncoderLayer(config) for _ in range(num_plain))

    def forward(
        self, source: Tensor, mask: Tensor, entity_mask: Tensor | None = None
    ) -> EncoderOutput:
        x = self.embedding(source)
        for layer in self.layers:
            x = layer(x, mask)
        if self.top is None:
            return EncoderOutput(x, mask, x.new_zeros(()))
        return EncoderOutput(*self.top(x, mask, entity_mask))


class Decoder(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.embedding = InputEmbedding(config)
        self.layers = nn.ModuleList(DecoderLayer(config) for _ in range(config.num_decoder_layers))
        if config.output_head == "hypersphere":
            self.head = HypersphereHead(config.d_model, config.vocab_size)
        else:
            self.head = nn.Linear(config.d_model, config.vocab_size)

    def forward(
        self,
        target: Tensor,
        memory: Tensor,
        memory_mask: Tensor,
        target_mask: Tensor | None = None,
        cache: list[DecoderLayerCache] | None = None,
    ) -> Tensor:
        """With ``cache``, ``target`` holds only the tokens that are not in the cache yet."""
        offset = cache[0].self_attn.length if cache else 0
        x = self.embedding(target, offset)
        for i, layer in enumerate(self.layers):
            x = layer(x, memory, memory_mask, target_mask, cache[i] if cache else None)
        return self.head(x)

    def new_cache(self) -> list[DecoderLayerCache]:
        return [DecoderLayerCache() for _ in self.layers]


class Seq2SeqTransformer(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.encoder = Encoder(config)
        self.decoder = Decoder(config)
        if config.tie_embeddings:
            shared = self.encoder.embedding.tokens.weight
            self.decoder.embedding.tokens.weight = shared
            self.decoder.head.weight = shared

    def forward(
        self,
        source: Tensor,
        target: Tensor,
        source_mask: Tensor,
        target_mask: Tensor,
        entity_mask: Tensor | None = None,
    ) -> ModelOutput:
        encoded = self.encoder(source, source_mask, entity_mask)
        logits = self.decoder(target, encoded.memory, encoded.mask, target_mask)
        return ModelOutput(logits, encoded.aux_loss)


def count_parameters(model: nn.Module) -> int:
    """Number of trainable weights; tied weights count once."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
