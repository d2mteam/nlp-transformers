import math

import torch

from vnsum.decoding.penalty import GTFPenalty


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
