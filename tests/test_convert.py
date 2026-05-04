import pytest

from vnsum.training.convert import convert_state_dict

# Parameter names as they appear in checkpoints of the original notebooks.
RENAMED = {
    # Baseline
    "encoder.embedding.lut.weight": "encoder.embedding.tokens.weight",
    "encoder.layers.0.self_attn.linears.0.weight": "encoder.layers.0.self_attn.q_proj.weight",
    "encoder.layers.0.feed_forward.linear_1.bias": "encoder.layers.0.feed_forward.up_proj.bias",
    "encoder.layers.0.sublayer.1.layer_norm.a_2": (
        "encoder.layers.0.feed_forward_residual.norm.gain"
    ),
    "decoder.layers.3.masked_attn.linears.3.bias": "decoder.layers.3.self_attn.out_proj.bias",
    "decoder.layers.3.attn.linears.1.weight": "decoder.layers.3.cross_attn.k_proj.weight",
    "decoder.layers.3.sublayer.1.layer_norm.b_2": "decoder.layers.3.cross_attn_residual.norm.bias",
    "decoder.linear.weight": "decoder.head.weight",
    # Modern variants, here saved from nn.DataParallel
    "module.encoder.embedding.weight": "encoder.embedding.tokens.weight",
    "module.encoder.attn_encode_layer.2.attn.linears.2.weight": (
        "encoder.layers.2.self_attn.v_proj.weight"
    ),
    "module.encoder.attn_encode_layer.2.swiglu.w_gate.weight": (
        "encoder.layers.2.feed_forward.gate_proj.weight"
    ),
    "module.encoder.attn_encode_layer.2.residual.0.norm.g": (
        "encoder.layers.2.self_attn_residual.norm.gain"
    ),
    "module.decoder.layers.0.cross_attn.linears.0.weight": (
        "decoder.layers.0.cross_attn.q_proj.weight"
    ),
    "module.decoder.linear.gamma": "decoder.head.gamma",
    # Special encoder layers
    "encoder.bi_mamba_block.bi_mamba.mamba_backward.A_log": (
        "encoder.top.mixer.bi_mamba.backward_scan.A_log"
    ),
    "encoder.bi_mamba_block.swiglu.w_up.weight": "encoder.top.mixer.feed_forward.up_proj.weight",
    "encoder.bi_mamba_block.pipe_gate.weight": "encoder.top.direction_gate.weight",
    "encoder.bi_mamba_block.pipe_semantic.bias": "encoder.top.mixer.semantic_proj.bias",
    "encoder.bi_mamba_block.gate_fusion.weight": "encoder.top.gate_fusion.weight",
    "encoder.bi_mamba_block.norm.g": "encoder.top.mixer.norm.gain",
    "encoder.entity_guided_block.attn.linears.3.weight": (
        "encoder.top.layer.self_attn.out_proj.weight"
    ),
    "encoder.entity_guided_block.residual.1.norm.g": (
        "encoder.top.layer.feed_forward_residual.norm.gain"
    ),
    "encoder.entity_guided_block.entity_predictor.bias": "encoder.top.entity_prompt.predictor.bias",
    "encoder.entity_guided_block.prob_to_prompt.weight": (
        "encoder.top.entity_prompt.score_to_prompt.weight"
    ),
}


@pytest.mark.parametrize(("old", "new"), RENAMED.items())
def test_original_names_are_translated(old, new):
    assert convert_state_dict({old: 0}) == {new: 0}


def test_buffers_without_weights_are_dropped():
    assert convert_state_dict({"encoder.pe.pe": 0, "decoder.linear.output_scale": 0}) == {}
