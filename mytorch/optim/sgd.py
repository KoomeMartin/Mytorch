from .optimizer import Optimizer


class SGD(Optimizer):
    """Stochastic gradient descent with optional momentum."""

    def __init__(self, model, lr=0.1, momentum=0):
        super().__init__(model, lr)
        self.mu = momentum
        self.v = self._zeros()

    def step(self):
        for i, (layer, name, grad_name) in enumerate(self.params):
            self.v[i] = self.mu * self.v[i] + getattr(layer, grad_name)
            setattr(layer, name, getattr(layer, name) - self.lr * self.v[i])
