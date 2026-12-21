import numpy as np
import pytest
import torch
import torch.nn.functional as F

from mytorch import nn
from helpers import assert_close, check_layer, tensor


@pytest.fixture
def rng():
    np.random.seed(0)
    return np.random.default_rng(0)


@pytest.mark.parametrize("stride, padding, size", [(1, 0, 9), (2, 1, 9), (3, 0, 10), (2, 2, 8)])
@pytest.mark.parametrize("dims", [1, 2])
def test_conv(dims, stride, padding, size, rng):
    cls, torch_conv = [(nn.Conv1d, F.conv1d), (nn.Conv2d, F.conv2d)][dims - 1]
    layer = cls(2, 3, 3, stride, padding, bias_init_fn=lambda n: rng.normal(size=n))
    inner = getattr(layer, f"conv{dims}d_stride1")
    W, b = tensor(inner.W), tensor(inner.b)

    x = rng.normal(size=(2, 2) + (size,) * dims)
    check_layer(layer, lambda t: torch_conv(t, W, b, stride=stride, padding=padding), x)
    assert_close(inner.dLdW, W.grad)
    assert_close(inner.dLdb, b.grad)


@pytest.mark.parametrize("factor", [1, 2, 3])
@pytest.mark.parametrize("dims", [1, 2])
def test_conv_transpose(dims, factor, rng):
    cls, torch_conv = [(nn.ConvTranspose1d, F.conv_transpose1d),
                       (nn.ConvTranspose2d, F.conv_transpose2d)][dims - 1]
    K = 3
    layer = cls(2, 3, K, factor)
    inner = getattr(layer, f"conv{dims}d_stride1")
    W, b = tensor(inner.W), tensor(inner.b)
    spatial = tuple(range(2, 2 + dims))

    def reference(t):
        kernel = W.flip(spatial).transpose(0, 1)
        return torch_conv(t, kernel, b, stride=factor, padding=K - 1)

    check_layer(layer, reference, rng.normal(size=(2, 2) + (6,) * dims))
    assert_close(inner.dLdW, W.grad)
    assert_close(inner.dLdb, b.grad)


@pytest.mark.parametrize("kernel, stride, size", [(2, 2, 8), (3, 1, 7), (3, 2, 8)])
def test_pooling(kernel, stride, size, rng):
    x = rng.normal(size=(2, 3, size, size))
    check_layer(nn.MaxPool2d(kernel, stride), lambda t: F.max_pool2d(t, kernel, stride), x)
    check_layer(nn.MeanPool2d(kernel, stride), lambda t: F.avg_pool2d(t, kernel, stride), x)


@pytest.mark.parametrize("size", [6, 7, 8])
def test_downsample(size, rng):
    check_layer(nn.Downsample1d(3), lambda t: t[:, :, ::3], rng.normal(size=(2, 3, size)))
    check_layer(nn.Downsample2d(3), lambda t: t[:, :, ::3, ::3], rng.normal(size=(2, 3, size, size)))


def test_upsample_inserts_zeros():
    x = np.array([[[1.0, 2.0, 3.0]]])
    layer = nn.Upsample1d(2)
    assert_close(layer.forward(x), np.array([[[1.0, 0, 2, 0, 3]]]))
    assert_close(layer.backward(np.arange(5.0).reshape(1, 1, 5)), np.array([[[0.0, 2, 4]]]))
    assert nn.Upsample2d(3).forward(np.ones((1, 1, 2, 4))).shape == (1, 1, 4, 10)


def test_upsample_nearest(rng):
    def reference(t):
        return F.interpolate(t, scale_factor=3, mode="nearest")

    check_layer(nn.UpsampleNearest1d(3), reference, rng.normal(size=(2, 3, 4)))
    check_layer(nn.UpsampleNearest2d(3), reference, rng.normal(size=(2, 3, 4, 5)))
