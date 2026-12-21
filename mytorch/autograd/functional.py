"""
Backward functions for primitive operations.

Each takes the gradient of the loss with respect to the operation's output, then
the operation's inputs, and returns one gradient per input with that input's shape.
"""

import numpy as np


def unbroadcast(grad, shape):
    """Sum a gradient over the axes that NumPy broadcast in the forward pass."""
    grad = np.asarray(grad)
    if grad.ndim == 0:
        return np.ones(shape) * grad
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    for axis, size in enumerate(shape):
        if grad.shape[axis] != size:
            grad = grad.sum(axis=axis, keepdims=True)
    return grad


def identity_backward(grad_output, a):
    return grad_output


def neg_backward(grad_output, a):
    return -np.asarray(grad_output)


def add_backward(grad_output, a, b):
    return unbroadcast(grad_output, a.shape), unbroadcast(grad_output, b.shape)


def sub_backward(grad_output, a, b):
    return unbroadcast(grad_output, a.shape), unbroadcast(-grad_output, b.shape)


def mul_backward(grad_output, a, b):
    return unbroadcast(grad_output * b, a.shape), unbroadcast(grad_output * a, b.shape)


def div_backward(grad_output, a, b):
    a_grad = unbroadcast(grad_output / b, a.shape)
    b_grad = unbroadcast(-grad_output * a / (b**2), b.shape)
    return a_grad, b_grad


def matmul_backward(grad_output, a, b):
    """For 2-d matrices."""
    return grad_output @ b.T, a.T @ grad_output


def transpose_backward(grad_output, a):
    return grad_output.T


def log_backward(grad_output, a):
    return grad_output / a


def exp_backward(grad_output, a):
    return grad_output * np.exp(a)


def max_backward(grad_output, a):
    """For ``max(0, a)``, that is, ReLU."""
    return grad_output * (a > 0)


def tanh_backward(grad_output, a):
    return grad_output * (1 - np.tanh(a) ** 2)


def sum_backward(grad_output, a):
    return np.ones_like(a) * grad_output


def flatten_backward(grad_output, a):
    return grad_output.reshape(a.shape)


def softmax_cross_entropy_backward(grad_output, pred, target):
    """
    For the batch-mean loss. As the loss is where backpropagation starts,
    ``grad_output`` is ignored and taken to be 1.
    """
    shifted = pred - np.max(pred, axis=-1, keepdims=True)
    log_probs = shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    batch_size = pred.shape[0]
    return (np.exp(log_probs) - target) / batch_size, -log_probs / batch_size


def mse_backward(grad_output, pred, target):
    """``grad_output`` is ignored, as in ``softmax_cross_entropy_backward``."""
    pred_grad = 2 * (pred - target) / pred.size
    return pred_grad, -pred_grad


def conv1d_stride1_backward(dLdZ, A, weight, bias):
    dA = np.zeros_like(A)
    dW = np.zeros_like(weight)
    db = np.sum(dLdZ, axis=(0, 2))
    k = weight.shape[2]
    for i in range(dLdZ.shape[2]):
        dW += np.einsum("no,nck->ock", dLdZ[:, :, i], A[:, :, i:i + k])
        dA[:, :, i:i + k] += np.einsum("no,ock->nck", dLdZ[:, :, i], weight)
    return dA, dW, db


def conv2d_stride1_backward(dLdZ, A, weight, bias):
    dA = np.zeros_like(A)
    dW = np.zeros_like(weight)
    db = np.sum(dLdZ, axis=(0, 2, 3))
    kh, kw = weight.shape[2:]
    for i in range(dLdZ.shape[2]):
        for j in range(dLdZ.shape[3]):
            grad = dLdZ[:, :, i, j]
            dW += np.einsum("no,nchw->ochw", grad, A[:, :, i:i + kh, j:j + kw])
            dA[:, :, i:i + kh, j:j + kw] += np.einsum("no,ochw->nchw", grad, weight)
    return dA, dW, db


def downsampling1d_backward(dLdZ, A, factor):
    dA = np.zeros_like(A)
    dA[:, :, ::factor] = dLdZ
    return dA


def downsampling2d_backward(dLdZ, A, factor):
    dA = np.zeros_like(A)
    dA[:, :, ::factor, ::factor] = dLdZ
    return dA
