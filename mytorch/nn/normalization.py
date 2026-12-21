import numpy as np


class BatchNorm1d:
    """
    Batch normalisation for ``(N, C)`` inputs.

    ``alpha`` is the weight kept on the old running statistics, so it equals
    ``1 - momentum`` in PyTorch. The running variance uses the biased estimate.
    """

    def __init__(self, num_features, alpha=0.9):
        self.alpha = alpha
        self.eps = 1e-8

        self.BW = np.ones((1, num_features))
        self.Bb = np.zeros((1, num_features))
        self.dLdBW = np.zeros((1, num_features))
        self.dLdBb = np.zeros((1, num_features))

        self.running_M = np.zeros((1, num_features))
        self.running_V = np.ones((1, num_features))

    def forward(self, Z, eval=False):
        if eval:
            NZ = (Z - self.running_M) / np.sqrt(self.running_V + self.eps)
            return self.BW * NZ + self.Bb

        self.Z = Z
        self.N = Z.shape[0]
        self.M = np.mean(Z, axis=0, keepdims=True)
        self.V = np.var(Z, axis=0, keepdims=True)
        self.NZ = (Z - self.M) / np.sqrt(self.V + self.eps)

        self.running_M = self.alpha * self.running_M + (1 - self.alpha) * self.M
        self.running_V = self.alpha * self.running_V + (1 - self.alpha) * self.V
        return self.BW * self.NZ + self.Bb

    def backward(self, dLdBZ):
        self.dLdBb = np.sum(dLdBZ, axis=0, keepdims=True)
        self.dLdBW = np.sum(dLdBZ * self.NZ, axis=0, keepdims=True)

        # Z reaches the output directly, through the mean and through the variance.
        centered = self.Z - self.M
        std = np.sqrt(self.V + self.eps)
        dLdNZ = dLdBZ * self.BW
        dLdV = -0.5 * np.sum(dLdNZ * centered / std**3, axis=0, keepdims=True)
        dLdM = -np.sum(dLdNZ / std, axis=0, keepdims=True) - (
            2 / self.N
        ) * dLdV * np.sum(centered, axis=0, keepdims=True)
        return dLdNZ / std + dLdV * (2 / self.N) * centered + dLdM / self.N


class BatchNorm2d:
    """
    Per-channel batch normalisation for ``(N, C, H, W)`` inputs.

    The running variance uses the unbiased estimate, as PyTorch does.
    """

    def __init__(self, num_features, alpha=0.9):
        self.alpha = alpha
        self.eps = 1e-5
        shape = (1, num_features, 1, 1)

        self.BW = np.ones(shape)
        self.Bb = np.zeros(shape)
        self.dLdBW = np.zeros(shape)
        self.dLdBb = np.zeros(shape)

        self.running_M = np.zeros(shape)
        self.running_V = np.ones(shape)

    def __call__(self, Z, eval=False):
        return self.forward(Z, eval=eval)

    def forward(self, Z, eval=False):
        if eval:
            NZ = (Z - self.running_M) / np.sqrt(self.running_V + self.eps)
            return self.BW * NZ + self.Bb

        axes = (0, 2, 3)
        self.M = np.mean(Z, axis=axes, keepdims=True)
        self.V = np.var(Z, axis=axes, keepdims=True)
        unbiased_V = np.var(Z, axis=axes, keepdims=True, ddof=1)
        self.running_M = self.alpha * self.running_M + (1 - self.alpha) * self.M
        self.running_V = self.alpha * self.running_V + (1 - self.alpha) * unbiased_V

        self.NZ = (Z - self.M) / np.sqrt(self.V + self.eps)
        return self.BW * self.NZ + self.Bb

    def backward(self, dLdBZ):
        axes = (0, 2, 3)
        self.dLdBW = np.sum(dLdBZ * self.NZ, axis=axes, keepdims=True)
        self.dLdBb = np.sum(dLdBZ, axis=axes, keepdims=True)
        return _normalized_backward(dLdBZ * self.BW, self.NZ, self.V, self.eps, axes)


class LayerNorm1d:
    """Layer normalisation over the features of an ``(N, C)`` input."""

    def __init__(self, num_features, eps=1e-8):
        self.num_features = num_features
        self.eps = eps
        self.gamma = np.ones((1, num_features), dtype=np.float32)
        self.beta = np.zeros((1, num_features), dtype=np.float32)
        self.dLdgamma = np.zeros((1, num_features), dtype=np.float32)
        self.dLdbeta = np.zeros((1, num_features), dtype=np.float32)

    def forward(self, Z):
        self.M = np.mean(Z, axis=1, keepdims=True)
        self.V = np.var(Z, axis=1, keepdims=True)
        self.NZ = (Z - self.M) / np.sqrt(self.V + self.eps)
        return self.gamma * self.NZ + self.beta

    def backward(self, dLdBZ):
        self.dLdgamma = np.sum(dLdBZ * self.NZ, axis=0, keepdims=True)
        self.dLdbeta = np.sum(dLdBZ, axis=0, keepdims=True)
        return _normalized_backward(dLdBZ * self.gamma, self.NZ, self.V, self.eps, 1)


class LayerNorm2d:
    """
    Layer normalisation over ``(C, H, W)`` with element-wise affine parameters.

    ``normalized_shape`` is the ``(C, H, W)`` tuple. Computation is in float32.
    """

    def __init__(self, normalized_shape, eps=1e-5):
        self.normalized_shape = normalized_shape
        self.eps = eps
        shape = (1, *normalized_shape)
        self.gamma = np.ones(shape, dtype=np.float32)
        self.beta = np.zeros(shape, dtype=np.float32)
        self.dLdgamma = np.zeros(shape, dtype=np.float32)
        self.dLdbeta = np.zeros(shape, dtype=np.float32)

    def __call__(self, Z):
        return self.forward(Z)

    def forward(self, Z):
        axes = (1, 2, 3)
        Z = Z.astype(np.float32)
        self.M = np.mean(Z, axis=axes, keepdims=True)
        self.V = np.var(Z, axis=axes, keepdims=True)
        self.NZ = (Z - self.M) / np.sqrt(self.V + self.eps)
        return self.gamma * self.NZ + self.beta

    def backward(self, dLdBZ):
        dLdBZ = dLdBZ.astype(np.float32)
        self.dLdgamma = np.sum(dLdBZ * self.NZ, axis=0, keepdims=True)
        self.dLdbeta = np.sum(dLdBZ, axis=0, keepdims=True)
        return _normalized_backward(
            dLdBZ * self.gamma, self.NZ, self.V, self.eps, (1, 2, 3)
        )


def _normalized_backward(dLdNZ, NZ, V, eps, axes):
    """
    Gradient of ``NZ = (Z - mean) / sqrt(var + eps)`` with respect to Z.

    This is the three-path derivation written out in ``BatchNorm1d.backward``,
    simplified to one line: remove the mean of the gradient and its projection
    on NZ, then rescale.
    """
    mean = np.mean(dLdNZ, axis=axes, keepdims=True)
    projection = NZ * np.mean(dLdNZ * NZ, axis=axes, keepdims=True)
    return (dLdNZ - mean - projection) / np.sqrt(V + eps)
