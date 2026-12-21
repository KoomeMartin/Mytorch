import numpy as np


class Dropout:
    """Inverted dropout: survivors are scaled by ``1 / (1 - p)`` during training."""

    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, x, eval=False):
        return self.forward(x, eval=eval)

    def _mask_shape(self, x):
        return x.shape

    def forward(self, x, eval=False):
        if eval:
            return x
        self.mask = np.random.binomial(1, 1 - self.p, size=self._mask_shape(x))
        return x * self.mask / (1 - self.p)

    def backward(self, delta):
        return delta * self.mask / (1 - self.p)


class Dropout2d(Dropout):
    """Drops whole channels of an ``(N, C, H, W)`` input."""

    def _mask_shape(self, x):
        return (x.shape[0], x.shape[1], 1, 1)
