import pytest
import torch

from conftest import VARIANTS, tiny_config
from vnsum.data.tokenizer import PAD_ID
from vnsum.model.masks import padding_mask, target_mask
from vnsum.model.seq2seq import Seq2SeqTransformer


def run(model, source, target, entity_mask=None):
    masks = padding_mask(source, PAD_ID), target_mask(target, PAD_ID)
    return model(source, target, *masks, entity_mask)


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
