import math

import pytest
import torch

from conftest import VARIANTS, tiny_config
from vnsum.data.tokenizer import BOS_ID, EOS_ID, PAD_ID
from vnsum.decoding.greedy import greedy_decode
from vnsum.decoding.penalty import GTFPenalty
from vnsum.model.masks import padding_mask, target_mask
from vnsum.model.seq2seq import Seq2SeqTransformer


def decode_without_cache(model, source, max_len):
    """Slow but obviously correct: rerun the whole decoder for every new token."""
    target = torch.full((source.size(0), 1), BOS_ID)
    for _ in range(max_len):
        masks = padding_mask(source, PAD_ID), target_mask(target, PAD_ID)
        logits = model(source, target, *masks).logits
        target = torch.cat([target, logits[:, -1:].argmax(-1)], dim=1)
    return target[:, 1:]


@pytest.mark.parametrize("variant", VARIANTS)
def test_cache_gives_the_same_tokens_as_full_decoding(variant):
    model = Seq2SeqTransformer(tiny_config(variant)).eval()
    source = torch.randint(4, 50, (1, 9))
    expected = decode_without_cache(model, source, max_len=12)[0].tolist()
    if EOS_ID in expected:
        expected = expected[: expected.index(EOS_ID) + 1]
    assert greedy_decode(model, source, max_len=12)[0].tolist() == expected


def test_penalty_formula():
    counts = torch.tensor([1, 10, 1000])
    penalty = GTFPenalty(counts, freq_penalty=0.5, base_penalty=0.2)
    state = penalty.start(batch_size=1, device=torch.device("cpu"))
    for _ in range(2):
        state.update(torch.tensor([1]), active=torch.tensor([True]))

    rarity = 1 - math.log(10) / math.log(1000)
    expected = torch.tensor([[0.0, -(2 * 0.5 * rarity + 0.2), 0.0]])
    torch.testing.assert_close(state.apply(torch.zeros(1, 3)), expected)


def test_finished_rows_are_not_counted():
    state = GTFPenalty(torch.tensor([1, 5, 9]), 1.0, 1.0).start(2, torch.device("cpu"))
    state.update(torch.tensor([0, 1]), active=torch.tensor([False, True]))
    assert state.generated.tolist() == [[0, 0, 0], [0, 1, 0]]


def test_strong_penalty_stops_repetition():
    model = Seq2SeqTransformer(tiny_config("improved")).eval()
    source = torch.randint(4, 50, (2, 9))
    penalty = GTFPenalty(torch.ones(50).long() * 2, freq_penalty=0.0, base_penalty=1e4)
    for row in greedy_decode(model, source, max_len=20, penalty=penalty).tolist():
        tokens = [token for token in row if token != PAD_ID]
        assert len(tokens) == len(set(tokens))
