import pytest
import torch

from vnsum.layers.attention import KVCache, MultiHeadAttention
from vnsum.layers.mamba import BiMamba, Mamba
from vnsum.layers.norm import LayerNorm, RMSNorm
from vnsum.layers.output import HypersphereHead
from vnsum.layers.position import RotaryEmbedding, SinusoidalPositionalEncoding


def test_layer_norm_matches_torch():
    x = torch.randn(2, 5, 16)
    expected = torch.nn.functional.layer_norm(x, (16,), eps=1e-6)
    torch.testing.assert_close(LayerNorm(16)(x), expected)


def test_rms_norm_gives_unit_rms():
    y = RMSNorm(16)(7.0 * torch.randn(2, 5, 16))
    torch.testing.assert_close(y.pow(2).mean(-1), torch.ones(2, 5), atol=1e-4, rtol=0)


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


@pytest.mark.parametrize("use_rope", [False, True])
def test_cached_self_attention_equals_full_attention(use_rope):
    attention = MultiHeadAttention(16, 4, dropout=0.0, use_rope=use_rope)
    x = torch.randn(2, 6, 16)
    causal = torch.ones(6, 6, dtype=torch.bool).tril()

    cache = KVCache()
    steps = [attention(x[:, t : t + 1], cache=cache) for t in range(6)]

    torch.testing.assert_close(torch.cat(steps, dim=1), attention(x, mask=causal))


def test_masked_positions_do_not_influence_attention():
    attention = MultiHeadAttention(16, 4, dropout=0.0)
    query, context = torch.randn(1, 3, 16), torch.randn(1, 5, 16)
    mask = torch.tensor([True, True, True, False, False])
    changed = context.clone()
    changed[:, 3:] = 100.0
    torch.testing.assert_close(attention(query, context, mask), attention(query, changed, mask))


def test_mamba_is_causal_and_bimamba_is_not():
    x = torch.randn(1, 8, 32)
    changed = x.clone()
    changed[:, 5:] += 1.0

    mamba = Mamba(32)
    torch.testing.assert_close(mamba(x)[:, :5], mamba(changed)[:, :5])

    bi_mamba = BiMamba(32)
    assert not torch.allclose(bi_mamba(x)[1][:, :5], bi_mamba(changed)[1][:, :5])


def test_hypersphere_head_ignores_vector_length():
    head = HypersphereHead(16, 20)
    x = torch.randn(3, 16)
    torch.testing.assert_close(head(x), head(10 * x))
    assert head(x).abs().max() <= HypersphereHead.MAX_LOGIT
