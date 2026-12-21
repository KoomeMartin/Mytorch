import numpy as np
from scipy.special import erf


class Identity:
    def forward(self, Z):
        self.A = Z
        return self.A

    def backward(self, dLdA):
        return dLdA * np.ones(self.A.shape, dtype="f")


class Sigmoid:
    def forward(self, Z):
        self.A = 1 / (1 + np.exp(-Z))
        return self.A

    def backward(self, dLdA):
        return dLdA * self.A * (1 - self.A)


class Tanh:
    def forward(self, Z):
        self.A = np.tanh(Z)
        return self.A

    def backward(self, dLdA, state=None):
        """
        ``state`` lets backpropagation through time supply the hidden state of a
        given step, since this object only remembers the most recent output.
        """
        A = self.A if state is None else state
        return dLdA * (1 - A**2)


class ReLU:
    def forward(self, Z):
        self.A = np.maximum(0, Z)
        return self.A

    def backward(self, dLdA):
        return dLdA * np.where(self.A > 0, 1, 0).astype("f")


class GELU:
    """Exact GELU, ``Z * Phi(Z)``, with Phi the standard normal CDF."""

    def forward(self, Z):
        self.Z = Z
        self.A = 0.5 * Z * (1 + erf(Z / np.sqrt(2)))
        return self.A

    def backward(self, dLdA):
        cdf = 0.5 * (1 + erf(self.Z / np.sqrt(2)))
        pdf = np.exp(-(self.Z**2) / 2) / np.sqrt(2 * np.pi)
        return dLdA * (cdf + self.Z * pdf)


class Swish:
    """``Z * sigmoid(beta * Z)`` with a learnable ``beta`` (SiLU when beta is 1)."""

    def __init__(self, beta=1.0):
        self.beta = beta
        self.dLdbeta = 0.0

    def forward(self, Z):
        self.Z = Z
        self.sig = 1 / (1 + np.exp(-self.beta * Z))
        self.A = Z * self.sig
        return self.A

    def backward(self, dLdA):
        slope = self.sig * (1 - self.sig)
        self.dLdbeta = np.sum(dLdA * self.Z**2 * slope)
        return dLdA * (self.sig + self.beta * self.Z * slope)


class Softmax:
    """Softmax over any dimension of an array of any rank."""

    def __init__(self, dim=-1):
        self.dim = dim

    def forward(self, Z):
        if not -Z.ndim <= self.dim < Z.ndim:
            raise ValueError(f"dim {self.dim} is out of range for a {Z.ndim}-d input")

        # Shifting by the max leaves the result unchanged and prevents overflow.
        exp_Z = np.exp(Z - np.max(Z, axis=self.dim, keepdims=True))
        self.A = exp_Z / np.sum(exp_Z, axis=self.dim, keepdims=True)
        return self.A

    def backward(self, dLdA):
        # The Jacobian is diag(A) - A A^T, so its product with dLdA has a closed
        # form and never needs to be built explicitly.
        weighted_sum = np.sum(dLdA * self.A, axis=self.dim, keepdims=True)
        return self.A * (dLdA - weighted_sum)
