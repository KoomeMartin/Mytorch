"""
Attention layers.

Shape letters: N batch, H heads, L target length, S source length, E embedding
size, D head size. In every mask, True or 1 marks a position to ignore.
"""

import numpy as np

from .activation import Softmax
from .linear import Linear


class ScaledDotProductAttention:
    """``softmax(Q K^T / sqrt(D)) V`` for inputs of shape ``(N, ..., L or S, D)``."""

    def __init__(self):
        self.eps = 1e10
        self.softmax = Softmax(dim=-1)

    def forward(self, Q, K, V, mask=None):
        self.Q, self.K, self.V = Q, K, V
        scores = Q @ np.swapaxes(K, -1, -2) / np.sqrt(Q.shape[-1])

        if mask is None:
            self.attention_scores = self.softmax.forward(scores)
            return self.attention_scores @ V

        mask = np.asarray(mask, dtype=bool)
        weights = self.softmax.forward(np.where(mask, -self.eps, scores))

        # The softmax of a constant row is uniform, so a fully masked query would
        # attend to everything. Zero it here and in the softmax cache, so that the
        # output is zero and no gradient flows through the row.
        fully_masked = np.all(mask, axis=-1, keepdims=True)
        weights = np.where(fully_masked, 0.0, weights)
        self.softmax.A = weights
        self.attention_scores = weights
        return weights @ V

    def backward(self, d_output):
        d_V = np.swapaxes(self.attention_scores, -1, -2) @ d_output

        d_weights = d_output @ np.swapaxes(self.V, -1, -2)
        d_scores = self.softmax.backward(d_weights) / np.sqrt(self.Q.shape[-1])
        d_Q = d_scores @ self.K
        d_K = np.swapaxes(d_scores, -1, -2) @ self.Q
        return d_Q, d_K, d_V


class GroupedQueryAttention:
    """
    Attention in which groups of query heads share one key/value head.

    ``num_kv_heads == num_heads`` is multi-head attention and ``num_kv_heads == 1``
    is multi-query attention.
    """

    def __init__(self, embed_dim, num_heads, num_kv_heads):
        if min(embed_dim, num_heads, num_kv_heads) <= 0:
            raise ValueError("embed_dim, num_heads and num_kv_heads must be positive")
        if embed_dim % num_heads != 0:
            raise ValueError("embed_dim must be divisible by num_heads")
        if num_heads % num_kv_heads != 0:
            raise ValueError("num_heads must be divisible by num_kv_heads")

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = embed_dim // num_heads
        self.num_kv_groups = num_heads // num_kv_heads

        self.attention = ScaledDotProductAttention()

        kv_dim = num_kv_heads * self.head_dim
        self.q_proj = Linear(embed_dim, embed_dim)
        self.k_proj = Linear(embed_dim, kv_dim)
        self.v_proj = Linear(embed_dim, kv_dim)
        self.out_proj = Linear(embed_dim, embed_dim)

    def init_weights(self, Wq, bq, Wk, bk, Wv, bv, Wo, bo):
        self.q_proj.init_weights(Wq, bq)
        self.k_proj.init_weights(Wk, bk)
        self.v_proj.init_weights(Wv, bv)
        self.out_proj.init_weights(Wo, bo)

    def forward(self, query, key, value, key_padding_mask=None, attn_mask=None):
        """
        :param query: ``(N, L, E)``
        :param key: ``(N, S, E)``
        :param value: ``(N, S, E)``
        :param key_padding_mask: ``(N, S)``
        :param attn_mask: ``(L, S)``
        :return: ``(N, L, E)``
        """
        q = self._split_heads(self.q_proj.forward(query), self.num_heads)
        k = self._split_heads(self.k_proj.forward(key), self.num_kv_heads)
        v = self._split_heads(self.v_proj.forward(value), self.num_kv_heads)

        mask = self._merge_masks(key_padding_mask, attn_mask)
        out = self.attention.forward(q, self._repeat_kv(k), self._repeat_kv(v), mask)
        return self.out_proj.forward(self._concat_heads(out))

    def backward(self, d_output):
        """Return the gradients for query, key and value."""
        d_out = self._split_heads(self.out_proj.backward(d_output), self.num_heads)
        d_q, d_k, d_v = self.attention.backward(d_out)

        d_k = self._sum_kv_gradients(d_k)
        d_v = self._sum_kv_gradients(d_v)
        return (
            self.q_proj.backward(self._concat_heads(d_q)),
            self.k_proj.backward(self._concat_heads(d_k)),
            self.v_proj.backward(self._concat_heads(d_v)),
        )

    def _merge_masks(self, key_padding_mask, attn_mask):
        """Combine both masks into one that broadcasts to ``(N, H, L, S)``."""
        merged = None
        if key_padding_mask is not None:
            merged = np.asarray(key_padding_mask, dtype=bool)[:, None, None, :]
        if attn_mask is not None:
            expanded = np.asarray(attn_mask, dtype=bool)[None, None, :, :]
            merged = expanded if merged is None else np.logical_or(merged, expanded)
        return merged

    def _split_heads(self, x, num_heads):
        """``(N, T, H * D)`` to ``(N, H, T, D)``."""
        N, T, _ = x.shape
        return x.reshape(N, T, num_heads, self.head_dim).transpose(0, 2, 1, 3)

    def _concat_heads(self, x):
        """``(N, H, T, D)`` to ``(N, T, H * D)``."""
        N, H, T, D = x.shape
        return x.transpose(0, 2, 1, 3).reshape(N, T, H * D)

    def _repeat_kv(self, x):
        """Copy key/value heads so query head h uses head ``h // num_kv_groups``."""
        return np.repeat(x, self.num_kv_groups, axis=1)

    def _sum_kv_gradients(self, x):
        """Undo ``_repeat_kv``: the adjoint of a repeat is a sum over the copies."""
        N, _, S, D = x.shape
        return x.reshape(N, self.num_kv_heads, self.num_kv_groups, S, D).sum(axis=2)


class MultiHeadAttention(GroupedQueryAttention):
    """Every query head has its own key/value head."""

    def __init__(self, embed_dim, num_heads):
        super().__init__(embed_dim, num_heads, num_kv_heads=num_heads)


class MultiQueryAttention(GroupedQueryAttention):
    """All query heads share a single key/value head."""

    def __init__(self, embed_dim, num_heads):
        super().__init__(embed_dim, num_heads, num_kv_heads=1)
