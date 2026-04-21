from pathlib import Path

import pytest
import torch

from conftest import VARIANTS, tiny_config
from vnsum.config import load_config
from vnsum.data.tokenizer import PAD_ID
from vnsum.model.masks import padding_mask, target_mask
from vnsum.model.seq2seq import Seq2SeqTransformer, count_parameters

CONFIGS = Path(__file__).parent.parent / "configs"

# Printed by the original notebooks for the eight models of the report.
ORIGINAL_PARAMETER_COUNTS = {
    "01_baseline": 99_470_496,
    "02_improved": 99_418_272,
    "03_soft_prompt_mamba": 99_418_117,
    "04_entity_gated_mamba": 92_815_877,
    "05_hypersphere": 99_256_833,
    "06_entity_gated_mamba_ls": 92_815_877,
    "07_entity_guided_mamba": 92_816_386,
    "08_entity_guided_transformer": 99_257_858,
}


def run(model, source, target, entity_mask=None):
    masks = padding_mask(source, PAD_ID), target_mask(target, PAD_ID)
    return model(source, target, *masks, entity_mask)


@pytest.mark.parametrize(("name", "expected"), ORIGINAL_PARAMETER_COUNTS.items())
def test_configs_match_original_parameter_counts(name, expected):
    config = load_config(CONFIGS / f"{name}.yaml")
    with torch.device("meta"):  # shapes only, no memory
        model = Seq2SeqTransformer(config.model)
    assert config.name == name
    assert count_parameters(model) == expected


@pytest.mark.parametrize("variant", VARIANTS)
def test_every_weight_gets_a_gradient(variant):
    model = Seq2SeqTransformer(tiny_config(variant))
    source, target = torch.randint(4, 50, (2, 9)), torch.randint(4, 50, (2, 6))
    entity_mask = torch.zeros(2, 9)
    entity_mask[:, 2:4] = 1

    logits, aux_loss = run(model, source, target, entity_mask)
    assert logits.shape == (2, 6, 50)
    (logits.logsumexp(-1).mean() - logits[..., 5].mean() + aux_loss).backward()

    missing = [name for name, p in model.named_parameters() if p.grad is None]
    assert missing == []


@pytest.mark.parametrize("variant", VARIANTS)
def test_padding_does_not_change_the_output(variant):
    model = Seq2SeqTransformer(tiny_config(variant)).eval()
    source, target = torch.randint(4, 50, (1, 9)), torch.randint(4, 50, (1, 6))
    padded = torch.cat([source, torch.full((1, 4), PAD_ID)], dim=1)

    # The backward Mamba scan starts in the padding, so a tiny difference is expected there.
    tolerance = 1e-2 if "mamba" in variant else 1e-5
    torch.testing.assert_close(
        run(model, source, target).logits,
        run(model, padded, target).logits,
        atol=tolerance,
        rtol=0,
    )


def test_target_mask_hides_the_future():
    model = Seq2SeqTransformer(tiny_config("improved")).eval()
    source, target = torch.randint(4, 50, (1, 9)), torch.randint(4, 50, (1, 6))
    changed = target.clone()
    changed[:, 4:] = 7
    torch.testing.assert_close(
        run(model, source, target).logits[:, :4], run(model, source, changed).logits[:, :4]
    )


def test_tied_embeddings_share_one_matrix():
    model = Seq2SeqTransformer(tiny_config("hypersphere"))
    shared = model.encoder.embedding.tokens.weight
    assert model.decoder.embedding.tokens.weight is shared
    assert model.decoder.head.weight is shared


def test_gate_loss_rewards_open_gates_on_entities():
    model = Seq2SeqTransformer(tiny_config("entity_gated_mamba")).eval()
    source, target = torch.randint(4, 50, (1, 9)), torch.randint(4, 50, (1, 6))
    entity_mask = torch.zeros(1, 9)
    entity_mask[:, 3] = 1
    plain = run(model, source, target).aux_loss
    supervised = run(model, source, target, entity_mask).aux_loss
    assert supervised > plain > 0
