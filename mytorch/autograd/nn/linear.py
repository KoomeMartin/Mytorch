import numpy as np

from ..functional import add_backward, matmul_backward


class Linear:
    """
    ``x @ W.T + b.T``, recorded as a matrix product followed by an addition.

    W is ``(out_features, in_features)`` and b is ``(out_features, 1)``. Gradients
    accumulate in ``dW`` and ``db``.
    """

    def __init__(self, in_features, out_features, autograd_engine):
        bound = np.sqrt(1 / in_features)
        self.W = np.random.uniform(-bound, bound, size=(out_features, in_features))
        self.b = np.random.uniform(-bound, bound, size=(out_features, 1))
        self.dW = np.zeros(self.W.shape)
        self.db = np.zeros(self.b.shape)
        self.autograd_engine = autograd_engine

    def __call__(self, x):
        return self.forward(x)

    def forward(self, x):
        product = x @ self.W.T
        self.autograd_engine.add_operation(
            inputs=[x, self.W.T],
            output=product,
            gradients_to_update=[None, self.dW],
            backward_operation=_matmul_transposed_backward,
        )

        output = product + self.b.T
        self.autograd_engine.add_operation(
            inputs=[product, self.b.T],
            output=output,
            gradients_to_update=[None, self.db],
            backward_operation=_add_transposed_backward,
        )
        return output


# The operations see W.T and b.T, so the parameter gradients are transposed back
# to the layout of W and b before they are accumulated.
def _matmul_transposed_backward(grad_output, x, W_T):
    x_grad, W_T_grad = matmul_backward(grad_output, x, W_T)
    return x_grad, W_T_grad.T


def _add_transposed_backward(grad_output, x, b_T):
    x_grad, b_T_grad = add_backward(grad_output, x, b_T)
    return x_grad, b_T_grad.T
