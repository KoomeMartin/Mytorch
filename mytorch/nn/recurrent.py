import numpy as np

from .activation import Sigmoid, Tanh


class RNNCell:
    """
    Elman cell: ``h_t = tanh(x W_ih^T + b_ih + h_{t-1} W_hh^T + b_hh)``.

    Works on batches: x is ``(N, input_size)`` and h is ``(N, hidden_size)``.
    Gradients accumulate across calls to ``backward`` and are averaged over the
    batch, so call ``zero_grad`` before each sequence.
    """

    def __init__(self, input_size, hidden_size):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.activation = Tanh()

        h, d = hidden_size, input_size
        self.W_ih = np.random.randn(h, d)
        self.W_hh = np.random.randn(h, h)
        self.b_ih = np.random.randn(h)
        self.b_hh = np.random.randn(h)
        self.zero_grad()

    def init_weights(self, W_ih, W_hh, b_ih, b_hh):
        self.W_ih = W_ih
        self.W_hh = W_hh
        self.b_ih = b_ih
        self.b_hh = b_hh

    def zero_grad(self):
        h, d = self.hidden_size, self.input_size
        self.dW_ih = np.zeros((h, d))
        self.dW_hh = np.zeros((h, h))
        self.db_ih = np.zeros(h)
        self.db_hh = np.zeros(h)

    def __call__(self, x, h_prev_t):
        return self.forward(x, h_prev_t)

    def forward(self, x, h_prev_t):
        from_input = x @ self.W_ih.T + self.b_ih
        from_memory = h_prev_t @ self.W_hh.T + self.b_hh
        return self.activation.forward(from_input + from_memory)

    def backward(self, delta, h_t, h_prev_l, h_prev_t):
        """
        One step of backpropagation through time.

        :param delta: dL/dh_t, ``(N, hidden_size)``
        :param h_t: hidden state produced at this step, ``(N, hidden_size)``
        :param h_prev_l: input from the layer below at this step, ``(N, input_size)``
        :param h_prev_t: hidden state from the previous step, ``(N, hidden_size)``
        :return: gradients for ``h_prev_l`` and ``h_prev_t``
        """
        batch_size = delta.shape[0]
        dz = self.activation.backward(delta, state=h_t)

        self.dW_ih += dz.T @ h_prev_l / batch_size
        self.dW_hh += dz.T @ h_prev_t / batch_size
        self.db_ih += dz.sum(axis=0) / batch_size
        self.db_hh += dz.sum(axis=0) / batch_size

        return dz @ self.W_ih, dz @ self.W_hh


class GRUCell:
    """
    Gated recurrent unit for a single, unbatched time step.

        r_t = sigmoid(W_rx x + b_rx + W_rh h + b_rh)          reset gate
        z_t = sigmoid(W_zx x + b_zx + W_zh h + b_zh)          update gate
        n_t = tanh(W_nx x + b_nx + r_t * (W_nh h + b_nh))     candidate
        h_t = (1 - z_t) * n_t + z_t * h

    x is ``(input_size,)`` and h is ``(hidden_size,)``. Gradients accumulate.
    """

    def __init__(self, input_size, hidden_size):
        self.d = input_size
        self.h = hidden_size
        h, d = hidden_size, input_size

        self.Wrx = np.random.randn(h, d)
        self.Wzx = np.random.randn(h, d)
        self.Wnx = np.random.randn(h, d)

        self.Wrh = np.random.randn(h, h)
        self.Wzh = np.random.randn(h, h)
        self.Wnh = np.random.randn(h, h)

        self.brx = np.random.randn(h)
        self.bzx = np.random.randn(h)
        self.bnx = np.random.randn(h)

        self.brh = np.random.randn(h)
        self.bzh = np.random.randn(h)
        self.bnh = np.random.randn(h)

        self.r_act = Sigmoid()
        self.z_act = Sigmoid()
        self.h_act = Tanh()
        self.zero_grad()

    def init_weights(self, Wrx, Wzx, Wnx, Wrh, Wzh, Wnh, brx, bzx, bnx, brh, bzh, bnh):
        self.Wrx, self.Wzx, self.Wnx = Wrx, Wzx, Wnx
        self.Wrh, self.Wzh, self.Wnh = Wrh, Wzh, Wnh
        self.brx, self.bzx, self.bnx = brx, bzx, bnx
        self.brh, self.bzh, self.bnh = brh, bzh, bnh

    def zero_grad(self):
        h, d = self.h, self.d
        self.dWrx, self.dWzx, self.dWnx = (np.zeros((h, d)) for _ in range(3))
        self.dWrh, self.dWzh, self.dWnh = (np.zeros((h, h)) for _ in range(3))
        self.dbrx, self.dbzx, self.dbnx = (np.zeros(h) for _ in range(3))
        self.dbrh, self.dbzh, self.dbnh = (np.zeros(h) for _ in range(3))

    def __call__(self, x, h_prev_t):
        return self.forward(x, h_prev_t)

    def forward(self, x, h_prev_t):
        self.x = x
        self.hidden = h_prev_t

        self.r = self.r_act.forward(self.Wrx @ x + self.brx + self.Wrh @ h_prev_t + self.brh)
        self.z = self.z_act.forward(self.Wzx @ x + self.bzx + self.Wzh @ h_prev_t + self.bzh)
        self.q = self.Wnh @ h_prev_t + self.bnh
        self.n = self.h_act.forward(self.Wnx @ x + self.bnx + self.r * self.q)

        return (1 - self.z) * self.n + self.z * h_prev_t

    def backward(self, delta):
        """
        :param delta: dL/dh_t, ``(hidden_size,)``
        :return: gradients for x and for the previous hidden state
        """
        x, h_prev = self.x, self.hidden

        dn = delta * (1 - self.z)
        dz = delta * (h_prev - self.n)

        # Gradients with respect to each pre-activation.
        da_n = self.h_act.backward(dn)
        dq = da_n * self.r
        da_r = self.r_act.backward(da_n * self.q)
        da_z = self.z_act.backward(dz)

        self.dWnx += np.outer(da_n, x)
        self.dWnh += np.outer(dq, h_prev)
        self.dWzx += np.outer(da_z, x)
        self.dWzh += np.outer(da_z, h_prev)
        self.dWrx += np.outer(da_r, x)
        self.dWrh += np.outer(da_r, h_prev)

        self.dbnx += da_n
        self.dbnh += dq
        self.dbzx += da_z
        self.dbzh += da_z
        self.dbrx += da_r
        self.dbrh += da_r

        dx = self.Wnx.T @ da_n + self.Wzx.T @ da_z + self.Wrx.T @ da_r
        dh_prev_t = (delta * self.z + self.Wnh.T @ dq
                     + self.Wzh.T @ da_z + self.Wrh.T @ da_r)
        return dx, dh_prev_t
