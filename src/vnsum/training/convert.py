"""Convert checkpoints that were trained with the original Kaggle notebooks."""

from __future__ import annotations

import re
from pathlib import Path

import torch
from torch import Tensor

from vnsum.config import Config
from vnsum.model.seq2seq import Seq2SeqTransformer
from vnsum.training.checkpoint import load_checkpoint, save_checkpoint

# Applied in order; each rule sees the result of the ones before it.
RENAMES = [
    # Containers
    (r"^module\.", ""),
    (r"^encoder\.(encoder_layers|attn_encode_layer)\.", "encoder.layers."),
    (r"^encoder\.entity_guided_block\.(attn|swiglu|residual)\.", r"encoder.top.layer.\1."),
    (r"^encoder\.(entity_guided_block|bi_mamba_block)\.", "encoder.top."),
    (r"\.embedding\.(lut\.)?weight$", ".embedding.tokens.weight"),
    (r"^decoder\.linear\.", "decoder.head."),
    # Attention
    (r"^(decoder\.layers\.\d+)\.attn\.", r"\1.cross_attn."),
    (r"\.(masked_attn|attn)\.", ".self_attn."),
    (r"\.linears\.0\.", ".q_proj."),
    (r"\.linears\.1\.", ".k_proj."),
    (r"\.linears\.2\.", ".v_proj."),
    (r"\.linears\.3\.", ".out_proj."),
    # Two-way Mamba layer
    (r"^encoder\.top\.bi_mamba\.", "encoder.top.mixer.bi_mamba."),
    (r"\.bi_mamba\.mamba_(forward|backward)\.", r".bi_mamba.\1_scan."),
    (r"^encoder\.top\.(swiglu|norm)\.", r"encoder.top.mixer.\1."),
    (r"^encoder\.top\.pipe_semantic\.", "encoder.top.mixer.semantic_proj."),
    (r"^encoder\.top\.pipe_gate\.", "encoder.top.direction_gate."),
    (r"^encoder\.top\.entity_predictor\.", "encoder.top.entity_prompt.predictor."),
    (r"^encoder\.top\.prob_to_prompt\.", "encoder.top.entity_prompt.score_to_prompt."),
    # Feed-forward
    (r"\.swiglu\.w_(gate|up|down)\.", r".feed_forward.\1_proj."),
    (r"\.feed_forward\.linear_1\.", ".feed_forward.up_proj."),
    (r"\.feed_forward\.linear_2\.", ".feed_forward.down_proj."),
    # Residual connections and norms
    (r"^(decoder\..*)\.sublayer\.1\.", r"\1.cross_attn_residual."),
    (r"\.(sublayer|residual)\.0\.", ".self_attn_residual."),
    (r"\.(sublayer|residual)\.[12]\.", ".feed_forward_residual."),
    (r"\.layer_norm\.", ".norm."),
    (r"\.norm\.(a_2|g)$", ".norm.gain"),
    (r"\.norm\.b_2$", ".norm.bias"),
]
UNUSED = re.compile(r"\.pe\.pe$|\.output_scale$")  # buffers that carry no learned weights


def convert_state_dict(state: dict[str, Tensor]) -> dict[str, Tensor]:
    converted = {}
    for name, tensor in state.items():
        if UNUSED.search(name):
            continue
        for pattern, replacement in RENAMES:
            name = re.sub(pattern, replacement, name)
        converted[name] = tensor
    return converted


def convert_checkpoint(source: str | Path, target: str | Path, config: Config) -> None:
    """``config`` must describe the same variant; a mismatch raises an error."""
    checkpoint = load_checkpoint(source)
    state = convert_state_dict(checkpoint["model_state_dict"])
    config.model.vocab_size = state["encoder.embedding.tokens.weight"].size(0)
    with torch.device("meta"):
        model = Seq2SeqTransformer(config.model)
    model.load_state_dict(state, assign=True)
    save_checkpoint(
        Path(target),
        config,
        model,
        epoch=checkpoint["epoch"],
        val_loss=checkpoint["best_val_loss"],
    )
