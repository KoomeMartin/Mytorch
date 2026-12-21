from mytorch.nn import Linear, ReLU


class MLP:
    """
    Linear layers of the given sizes, each followed by a ReLU.

    ``Linear`` starts at zero, so call ``init_weights`` on each linear layer
    (``layers[::2]``) before training.
    """

    def __init__(self, sizes):
        self.layers = []
        for in_features, out_features in zip(sizes[:-1], sizes[1:]):
            self.layers += [Linear(in_features, out_features), ReLU()]

    def forward(self, A):
        for layer in self.layers:
            A = layer.forward(A)
        return A

    def backward(self, dLdA):
        for layer in reversed(self.layers):
            dLdA = layer.backward(dLdA)
        return dLdA


class MLP0(MLP):
    """No hidden layers."""

    def __init__(self):
        super().__init__([2, 3])


class MLP1(MLP):
    """One hidden layer."""

    def __init__(self):
        super().__init__([2, 3, 2])


class MLP4(MLP):
    """Four hidden layers."""

    def __init__(self):
        super().__init__([2, 4, 8, 8, 4, 2])
