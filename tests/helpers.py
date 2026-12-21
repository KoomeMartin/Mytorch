import numpy as np
import torch


def tensor(x):
    """A float64 leaf tensor that tracks gradients."""
    return torch.tensor(np.asarray(x), dtype=torch.float64, requires_grad=True)


def assert_close(actual, expected, atol=1e-8):
    if isinstance(expected, torch.Tensor):
        expected = expected.detach().numpy()
    assert np.shape(actual) == expected.shape
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=1e-6)


def check_layer(layer, torch_fn, x, atol=1e-8, forward_kwargs=None):
    """
    Compare a layer with its PyTorch equivalent on the output and input gradient.

    A random upstream gradient is used, because all-ones hides mistakes in layers
    whose gradient sums to zero, such as softmax and the normalisation layers.
    """
    x_t = tensor(x)
    out = layer.forward(x, **(forward_kwargs or {}))
    out_t = torch_fn(x_t)
    assert_close(out, out_t, atol)

    upstream = np.random.default_rng(1).normal(size=out.shape)
    out_t.backward(torch.tensor(upstream))
    assert_close(layer.backward(upstream), x_t.grad, atol)
