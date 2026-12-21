import numpy as np

from ..functional import mse_backward, softmax_cross_entropy_backward


class Loss:
    """
    Base class. Losses are called as ``loss_fn(y, y_hat)``, target first, and
    ``loss_fn.backward()`` starts backpropagation through the whole tape.
    """

    def __init__(self, autograd_engine):
        self.autograd_engine = autograd_engine
        self.loss_val = None

    def __call__(self, y, y_hat):
        return self.forward(y, y_hat)

    def forward(self, y, y_hat):
        raise NotImplementedError

    def backward(self):
        self.autograd_engine.backward(np.ones_like(self.loss_val))

    def _record(self, y, y_hat, loss, backward_operation):
        self.loss_val = np.array([loss])
        self.autograd_engine.add_operation(
            inputs=[y_hat, y],
            output=self.loss_val,
            gradients_to_update=[None, None],
            backward_operation=backward_operation,
        )
        return self.loss_val


class MSELoss(Loss):
    def forward(self, y, y_hat):
        if y.shape != y_hat.shape:
            raise ValueError("target and prediction must have the same shape")
        return self._record(y, y_hat, np.mean((y_hat - y) ** 2), mse_backward)


class SoftmaxCrossEntropy(Loss):
    """``y_hat`` holds logits and ``y`` holds one-hot or soft targets, both ``(N, C)``."""

    def forward(self, y, y_hat):
        if y.shape != y_hat.shape:
            raise ValueError("target and prediction must have the same shape")
        shifted = y_hat - np.max(y_hat, axis=-1, keepdims=True)
        log_probs = shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
        loss = -np.sum(y * log_probs) / y_hat.shape[0]
        return self._record(y, y_hat, loss, softmax_cross_entropy_backward)
