import numpy as np
import pytest
import torch
import torch.nn.functional as F

from mytorch import nn
from helpers import assert_close, tensor

N, L, S, E, H = 2, 4, 5, 8, 4


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def _torch_attention(q, k, v, weights, kv_heads, mask):
    """Grouped-query attention written with PyTorch primitives. True masks out."""
    Wq, bq, Wk, bk, Wv, bv, Wo, bo = weights

    def split(x, heads):
        return x.view(N, -1, heads, E // H).transpose(1, 2)

    q = split(F.linear(q, Wq, bq), H)
    k = split(F.linear(k, Wk, bk), kv_heads).repeat_interleave(H // kv_heads, 1)
    v = split(F.linear(v, Wv, bv), kv_heads).repeat_interleave(H // kv_heads, 1)
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=None if mask is None else ~mask)
    return F.linear(out.transpose(1, 2).reshape(N, L, E), Wo, bo)


@pytest.mark.parametrize("masks", ["none", "padding", "attention", "both"])
@pytest.mark.parametrize("make, kv_heads", [
    (lambda: nn.MultiHeadAttention(E, H), H),
    (lambda: nn.GroupedQueryAttention(E, H, 2), 2),
    (lambda: nn.MultiQueryAttention(E, H), 1),
], ids=["multi-head", "grouped-query", "multi-query"])
def test_attention(make, kv_heads, masks, rng):
    layer, kv_dim = make(), kv_heads * E // H
    shapes = [(E, E), E, (kv_dim, E), kv_dim, (kv_dim, E), kv_dim, (E, E), E]
    weights = [rng.normal(size=s) for s in shapes]
    layer.init_weights(*weights)
    weights_t = [tensor(w) for w in weights]

    padding = attention = merged = None
    if masks in ("padding", "both"):
        padding = np.array([[0, 0, 0, 0, 1], [0, 0, 0, 1, 1]])
        merged = torch.tensor(padding, dtype=torch.bool)[:, None, None, :]
    if masks in ("attention", "both"):
        attention = np.triu(np.ones((L, S)), k=1)
        attention_t = torch.tensor(attention, dtype=torch.bool)[None, None]
        merged = attention_t if merged is None else merged | attention_t

    inputs = [rng.normal(size=(N, T, E)) for T in (L, S, S)]
    inputs_t = [tensor(x) for x in inputs]
    out_t = _torch_attention(*inputs_t, weights_t, kv_heads, merged)
    upstream = rng.normal(size=(N, L, E))
    out_t.backward(torch.tensor(upstream))

    assert_close(layer.forward(*inputs, padding, attention), out_t)
    for grad, x_t in zip(layer.backward(upstream), inputs_t):
        assert_close(grad, x_t.grad)
    projections = [layer.q_proj, layer.k_proj, layer.v_proj, layer.out_proj]
    for i, projection in enumerate(projections):
        assert_close(projection.dLdW, weights_t[2 * i].grad)
        assert_close(projection.dLdb, weights_t[2 * i + 1].grad)


def test_multi_head_matches_torch_module(rng):
    reference = torch.nn.MultiheadAttention(E, H, batch_first=True).double()
    Wq, Wk, Wv = reference.in_proj_weight.detach().numpy().reshape(3, E, E)
    bq, bk, bv = reference.in_proj_bias.detach().numpy().reshape(3, E)
    layer = nn.MultiHeadAttention(E, H)
    layer.init_weights(Wq, bq, Wk, bk, Wv, bv,
                       reference.out_proj.weight.detach().numpy(),
                       reference.out_proj.bias.detach().numpy())
    q, k, v = (rng.normal(size=(N, T, E)) for T in (L, S, S))
    expected, _ = reference(*(torch.tensor(x) for x in (q, k, v)))
    assert_close(layer.forward(q, k, v), expected)


def test_fully_masked_query_gives_zero_output_and_gradient(rng):
    layer = nn.ScaledDotProductAttention()
    Q, K, V = (rng.normal(size=(1, 1, 3, 4)) for _ in range(3))
    mask = np.zeros((1, 1, 3, 3), dtype=bool)
    mask[..., 1, :] = True
    out = layer.forward(Q, K, V, mask)
    assert (out[..., 1, :] == 0).all() and (out[..., 0, :] != 0).all()
    dQ, dK, dV = layer.backward(rng.normal(size=out.shape))
    assert (dQ[..., 1, :] == 0).all()
    assert all(np.isfinite(g).all() for g in (dQ, dK, dV))


@pytest.mark.parametrize("args", [(0, 1, 1), (8, 3, 1), (8, 4, 3), (8, 4, 0)])
def test_invalid_head_counts(args):
    with pytest.raises(ValueError):
        nn.GroupedQueryAttention(*args)
