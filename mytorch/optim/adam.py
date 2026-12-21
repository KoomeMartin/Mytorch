import numpy as np

from .optimizer import Optimizer


class Adam(Optimizer):
    """Adam: step sizes from bias-corrected first and second moment estimates."""

    def __init__(self, model, lr, beta1=0.9, beta2=0.999, eps=1e-8):
        super().__init__(model, lr)
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t = 0
        self.m = self._zeros()
        self.v = self._zeros()

    def step(self):
        self.t += 1
        for i, (layer, name, grad_name) in enumerate(self.params):
            grad = getattr(layer, grad_name)
            self.m[i] = self.beta1 * self.m[i] + (1 - self.beta1) * grad
            self.v[i] = self.beta2 * self.v[i] + (1 - self.beta2) * grad**2

            m_hat = self.m[i] / (1 - self.beta1**self.t)
            v_hat = self.v[i] / (1 - self.beta2**self.t)
            update = self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
            setattr(layer, name, getattr(layer, name) - update)
