import torch

from vnsum.layers.position import RotaryEmbedding, SinusoidalPositionalEncoding


def test_rope_depends_only_on_relative_distance():
    rope = RotaryEmbedding(8)
    q, k = torch.randn(1, 1, 1, 8), torch.randn(1, 1, 1, 8)

    def score(q_position, k_position):
        return (rope(q, q_position) * rope(k, k_position)).sum()

    torch.testing.assert_close(score(3, 1), score(53, 51))
    assert not torch.isclose(score(3, 1), score(3, 2))


def test_sinusoidal_offset_continues_the_sequence():
    positions = SinusoidalPositionalEncoding(8, dropout=0.0)
    x = torch.zeros(1, 6, 8)
    torch.testing.assert_close(positions(x)[:, 4:], positions(x[:, 4:], offset=4))
