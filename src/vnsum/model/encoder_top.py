"""Special last layers of the encoder: Mamba compression and named-entity guidance.

Every layer here maps ``(x, mask, entity_mask)`` to ``(x, mask, aux_loss)``. ``mask`` is a
(B, 1, 1, S) padding mask. ``entity_mask`` is (B, S) with 1 on tokens that belong to a named
entity. It is only given during training; at inference the model relies on its own scores.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from vnsum.config import ModelConfig
from vnsum.layers.feedforward import SwiGLU
from vnsum.layers.mamba import BiMamba
from vnsum.layers.norm import RMSNorm
from vnsum.model.blocks import EncoderLayer

EPS = 1e-6
TopOutput = tuple[Tensor, Tensor, Tensor]


class BiMambaMixer(nn.Module):
    """RMSNorm -> two-way Mamba -> SwiGLU, returning both directions separately."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.bi_mamba = BiMamba(d_model)
        self.feed_forward = SwiGLU(d_model, d_ff)
        self.semantic_proj = nn.Linear(d_model, d_model)

    def forward(self, x: Tensor, keep: Tensor) -> tuple[Tensor, Tensor]:
        """``keep`` is (B, S, 1) with 1 on real tokens and 0 on padding."""
        # Padding gets a tiny constant instead of 0, which would cause NaN gradients.
        h = self.norm(x) * keep + (1.0 - keep) * EPS
        forward, backward = self.bi_mamba(h)
        return self.feed_forward(forward * keep), self.feed_forward(backward * keep)

    def merge(self, forward: Tensor, backward: Tensor, keep: Tensor) -> Tensor:
        return (self.semantic_proj(forward) + self.semantic_proj(backward)) * keep


class SoftPromptMambaLayer(nn.Module):
    """Scores every token and hands only the best ones to the decoder.

    The auxiliary loss is the mean gate value, which pushes the model to keep few tokens.
    With ``use_entities`` it also rewards high gates on entity tokens, and those tokens are
    always kept during training (Entity Gated Mamba).
    """

    def __init__(self, config: ModelConfig, use_entities: bool, min_gate: float = 0.1) -> None:
        super().__init__()
        self.use_entities = use_entities
        self.min_gate = min_gate
        self.mixer = BiMambaMixer(config.d_model, config.d_ff_top or config.d_ff)
        self.direction_gate = nn.Linear(config.d_model, 1)
        self.gate_fusion = nn.Linear(2, 1)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: Tensor, mask: Tensor, entity_mask: Tensor | None = None) -> TopOutput:
        keep = mask[:, 0, 0, :, None].to(x.dtype)
        forward, backward = self.mixer(x, keep)

        gate_logits = self.gate_fusion(
            torch.cat([self.direction_gate(forward), self.direction_gate(backward)], dim=-1)
        )
        gate = gate_logits.sigmoid() * keep

        # The gate only shapes the gradient: `gated - gated.detach()` is zero in the forward
        # pass, so the values that reach the decoder are not scaled by it.
        semantic = self.mixer.merge(forward, backward, keep)
        gated = semantic * gate
        x = x + self.dropout(semantic + (gated - gated.detach()))

        aux_loss = gate.sum() / (keep.sum() + EPS)
        if self.use_entities and entity_mask is not None:
            is_entity = entity_mask[..., None].to(x.dtype) * keep
            miss = F.softplus(-gate_logits)  # = -log(sigmoid(gate_logits))
            aux_loss = aux_loss + (miss * is_entity).sum() / (is_entity.sum() + EPS)
            gate = torch.where(is_entity > 0, torch.ones_like(gate), gate)

        return *self._select(x, mask, gate.squeeze(-1)), aux_loss

    def _select(self, x: Tensor, mask: Tensor, gate: Tensor) -> tuple[Tensor, Tensor]:
        """Keep the k best tokens of each row, where the fullest row decides k."""
        k = max(1, int((gate > self.min_gate).sum(dim=1).max()))
        index = gate.topk(k, dim=1).indices
        selected = x.gather(1, index[..., None].expand(-1, -1, x.size(-1)))
        selected_mask = mask[:, 0, 0, :].gather(1, index)
        selected_mask[:, 0] = True  # the decoder needs at least one position to look at
        return selected, selected_mask[:, None, None, :]


class EntityPrompt(nn.Module):
    """Predicts which tokens are entities and adds that score to the token vectors."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.predictor = nn.Linear(d_model, 1)
        self.score_to_prompt = nn.Linear(1, d_model, bias=False)

    def forward(self, x: Tensor, keep: Tensor, entity_mask: Tensor | None) -> tuple[Tensor, Tensor]:
        logits = self.predictor(x)
        score = logits.sigmoid() * keep
        aux_loss = x.new_zeros(())
        if entity_mask is not None:
            target = entity_mask[..., None].to(x.dtype) * keep
            token_loss = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
            aux_loss = (token_loss * keep).sum() / keep.sum()
            score = torch.where(target > 0, torch.ones_like(score), score)
        return x + self.score_to_prompt(score), aux_loss


class EntityGuidedAttentionLayer(nn.Module):
    """Entity prompt followed by a normal encoder layer (Entity Guided Pure Transformer)."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.entity_prompt = EntityPrompt(config.d_model)
        self.layer = EncoderLayer(config, config.d_ff_top)

    def forward(self, x: Tensor, mask: Tensor, entity_mask: Tensor | None = None) -> TopOutput:
        keep = mask[:, 0, 0, :, None].to(x.dtype)
        x, aux_loss = self.entity_prompt(x, keep, entity_mask)
        return self.layer(x, mask), mask, aux_loss


class EntityGuidedMambaLayer(nn.Module):
    """Entity prompt followed by a two-way Mamba (Entity Guided Hybrid Mamba)."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.entity_prompt = EntityPrompt(config.d_model)
        self.mixer = BiMambaMixer(config.d_model, config.d_ff_top or config.d_ff)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: Tensor, mask: Tensor, entity_mask: Tensor | None = None) -> TopOutput:
        keep = mask[:, 0, 0, :, None].to(x.dtype)
        x, aux_loss = self.entity_prompt(x, keep, entity_mask)
        forward, backward = self.mixer(x, keep)
        return x + self.dropout(self.mixer.merge(forward, backward, keep)), mask, aux_loss


def build_encoder_top(config: ModelConfig) -> nn.Module | None:
    match config.encoder_top:
        case "soft_prompt_mamba":
            return SoftPromptMambaLayer(config, use_entities=False)
        case "entity_gated_mamba":
            return SoftPromptMambaLayer(config, use_entities=True)
        case "entity_guided_mamba":
            return EntityGuidedMambaLayer(config)
        case "entity_guided_attention":
            return EntityGuidedAttentionLayer(config)
    return None
