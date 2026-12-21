import numpy as np


class Linear:
    """
    Affine map ``Z = A W^T + b`` over the last dimension.

    Shapes: A ``(*, in_features)``, W ``(out_features, in_features)``,
    b ``(out_features,)``, Z ``(*, out_features)``.

    Weights start at zero. Load real values with ``init_weights`` before training.
    """

    def __init__(self, in_features, out_features):
        self.W = np.zeros((out_features, in_features))
        self.b = np.zeros(out_features)
        self.dLdW = np.zeros_like(self.W)
        self.dLdb = np.zeros_like(self.b)

    def __call__(self, A):
        return self.forward(A)

    def init_weights(self, W, b):
        self.W = W
        self.b = b

    def forward(self, A):
        self.A = A
        return A @ self.W.T + self.b

    def backward(self, dLdZ):
        # Every leading dimension is a batch dimension, so flatten them together.
        A_flat = self.A.reshape(-1, self.A.shape[-1])
        dLdZ_flat = dLdZ.reshape(-1, dLdZ.shape[-1])

        self.dLdW = dLdZ_flat.T @ A_flat
        self.dLdb = dLdZ_flat.sum(axis=0)
        return dLdZ @ self.W
