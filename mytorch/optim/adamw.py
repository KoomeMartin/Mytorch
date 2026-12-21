from .adam import Adam


class AdamW(Adam):
    """Adam with decoupled weight decay: shrink the weights, then take an Adam step."""

    def __init__(self, model, lr, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.01):
        super().__init__(model, lr, beta1, beta2, eps)
        self.weight_decay = weight_decay

    def step(self):
        for layer, name, _ in self.params:
            param = getattr(layer, name)
            setattr(layer, name, param - self.lr * self.weight_decay * param)
        super().step()
