import numpy as np

from mytorch.nn import Linear, RNNCell


class RNNPhonemeClassifier:
    """A stack of RNN cells whose final hidden state is classified by a linear layer."""

    def __init__(self, input_size, hidden_size, output_size, num_layers=2):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.rnn = [
            RNNCell(input_size if i == 0 else hidden_size, hidden_size)
            for i in range(num_layers)
        ]
        self.output_layer = Linear(hidden_size, output_size)

    def init_weights(self, rnn_weights, linear_weights):
        """
        :param rnn_weights: ``[W_ih, W_hh, b_ih, b_hh]`` for each layer
        :param linear_weights: ``[W, b]``
        """
        for cell, weights in zip(self.rnn, rnn_weights):
            cell.init_weights(*weights)
        self.output_layer.init_weights(*linear_weights)

    def __call__(self, x, h_0=None):
        return self.forward(x, h_0)

    def forward(self, x, h_0=None):
        """
        :param x: ``(N, seq_len, input_size)``
        :param h_0: ``(num_layers, N, hidden_size)``, zeros by default
        :return: logits, ``(N, output_size)``
        """
        batch_size, seq_len = x.shape[:2]
        if h_0 is None:
            hidden = np.zeros((self.num_layers, batch_size, self.hidden_size))
        else:
            hidden = h_0.copy()

        # hiddens[t] is the state before step t, so hiddens[t + 1] is its result.
        self.x = x
        self.hiddens = [hidden.copy()]
        for t in range(seq_len):
            layer_input = x[:, t, :]
            for l, cell in enumerate(self.rnn):
                hidden[l] = cell.forward(layer_input, hidden[l])
                layer_input = hidden[l]
            self.hiddens.append(hidden.copy())
        return self.output_layer(hidden[-1])

    def backward(self, delta):
        """
        Backpropagation through time.

        :param delta: gradient for the logits, ``(N, output_size)``
        :return: gradient for ``h_0`` averaged over the batch, matching the
            convention of ``RNNCell``
        """
        batch_size, seq_len = self.x.shape[:2]
        dh = np.zeros((self.num_layers, batch_size, self.hidden_size))
        dh[-1] = self.output_layer.backward(delta)

        for t in reversed(range(seq_len)):
            for l in reversed(range(self.num_layers)):
                h_t = self.hiddens[t + 1][l]
                h_prev_t = self.hiddens[t][l]
                h_prev_l = self.x[:, t, :] if l == 0 else self.hiddens[t + 1][l - 1]

                dx, dh[l] = self.rnn[l].backward(dh[l], h_t, h_prev_l, h_prev_t)
                if l > 0:
                    dh[l - 1] += dx
        return dh / batch_size
