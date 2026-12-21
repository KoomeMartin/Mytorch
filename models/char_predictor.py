import numpy as np

from mytorch.nn import GRUCell, Linear


class CharacterPredictor:
    """A GRU cell with a linear projection, run one time step at a time (inference only)."""

    def __init__(self, input_dim, hidden_dim, num_classes):
        self.gru = GRUCell(input_dim, hidden_dim)
        self.projection = Linear(hidden_dim, num_classes)
        self.projection.W = np.random.rand(num_classes, hidden_dim)
        self.num_classes = num_classes
        self.hidden_dim = hidden_dim

    def __call__(self, x, h):
        return self.forward(x, h)

    def forward(self, x, h):
        """Return the logits ``(num_classes,)`` and the next hidden state ``(hidden_dim,)``."""
        h_next = self.gru(x, h)
        return self.projection(h_next), h_next


def inference(net, inputs):
    """Run ``net`` over ``(seq_len, input_dim)`` and return ``(seq_len, num_classes)`` logits."""
    h = np.zeros(net.hidden_dim)
    logits = []
    for x in inputs:
        out, h = net(x, h)
        logits.append(out)
    return np.stack(logits)
