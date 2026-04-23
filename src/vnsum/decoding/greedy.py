"""Greedy decoding with a key/value cache."""

from __future__ import annotations

import torch
from torch import Tensor

from vnsum.data.tokenizer import BOS_ID, EOS_ID, PAD_ID
from vnsum.decoding.penalty import GTFPenalty
from vnsum.model.masks import padding_mask
from vnsum.model.seq2seq import Seq2SeqTransformer


@torch.inference_mode()
def greedy_decode(
    model: Seq2SeqTransformer,
    source: Tensor,
    max_len: int,
    penalty: GTFPenalty | None = None,
    amp: bool = True,
) -> Tensor:
    """Summarise a padded (B, S) batch. Returns (B, <= max_len) ids without <BOS>."""
    device = source.device
    batch_size = source.size(0)
    use_amp = amp and device.type == "cuda"

    with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
        encoded = model.encoder(source, padding_mask(source, PAD_ID))

    cache = model.decoder.new_cache()
    state = penalty.start(batch_size, device) if penalty else None
    token = torch.full((batch_size,), BOS_ID, device=device)
    active = torch.ones(batch_size, dtype=torch.bool, device=device)
    generated = []
    for _ in range(max_len):
        with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
            logits = model.decoder(token[:, None], encoded.memory, encoded.mask, cache=cache)
        logits = logits[:, -1].float()
        if state:
            logits = state.apply(logits)
        token = logits.argmax(dim=-1).masked_fill(~active, PAD_ID)
        generated.append(token)
        active = active & (token != EOS_ID)
        if not active.any():
            break
        if state:
            state.update(token, active)
    return torch.stack(generated, dim=1)
