import pytest
import torch

from vnsum.config import ModelConfig

VARIANTS = {
    "baseline": {"block": "classic", "d_ff": 64},
    "improved": {},
    "soft_prompt_mamba": {"encoder_top": "soft_prompt_mamba", "output_head": "hypersphere"},
    "entity_gated_mamba": {
        "encoder_top": "entity_gated_mamba",
        "output_head": "hypersphere",
        "tie_embeddings": True,
    },
    "hypersphere": {"output_head": "hypersphere", "tie_embeddings": True},
    "entity_guided_mamba": {
        "encoder_top": "entity_guided_mamba",
        "output_head": "hypersphere",
        "tie_embeddings": True,
    },
    "entity_guided_attention": {
        "encoder_top": "entity_guided_attention",
        "output_head": "hypersphere",
        "tie_embeddings": True,
    },
}


def tiny_config(variant: str) -> ModelConfig:
    values = {
        "vocab_size": 50,
        "d_model": 32,
        "num_heads": 4,
        "d_ff": 48,
        "num_encoder_layers": 2,
        "num_decoder_layers": 2,
        "block": "modern",
        **VARIANTS[variant],
    }
    return ModelConfig(**values)


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)
    torch.set_num_threads(2)
