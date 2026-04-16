"""Boolean attention masks. True marks a position that may be attended to."""

from __future__ import annotations

import torch
from torch import Tensor


def padding_mask(ids: Tensor, pad_id: int) -> Tensor:
    """(B, S) token ids -> (B, 1, 1, S)."""
    return (ids != pad_id)[:, None, None, :]


def target_mask(ids: Tensor, pad_id: int) -> Tensor:
    """Hide padding and future tokens: (B, T) token ids -> (B, 1, T, T)."""
    length = ids.size(1)
    causal = torch.ones(length, length, dtype=torch.bool, device=ids.device).tril()
    return padding_mask(ids, pad_id) & causal
