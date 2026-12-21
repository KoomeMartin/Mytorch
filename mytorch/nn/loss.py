import numpy as np


class MSELoss:
    """Mean squared error over all elements. A and Y have shape ``(N, C)``."""

    def forward(self, A, Y):
        self.A = A
        self.Y = Y
        return np.mean((A - Y) ** 2)

    def backward(self):
        return 2 * (self.A - self.Y) / self.A.size


class CrossEntropyLoss:
    """
    Softmax followed by cross-entropy, averaged over the batch.

    A holds logits and Y holds one-hot or soft targets, both ``(N, C)``.
    """

    def forward(self, A, Y):
        self.Y = Y
        self.N = A.shape[0]

        shifted = A - np.max(A, axis=1, keepdims=True)
        log_softmax = shifted - np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
        self.softmax = np.exp(log_softmax)
        return -np.sum(Y * log_softmax) / self.N

    def backward(self):
        return (self.softmax - self.Y) / self.N
