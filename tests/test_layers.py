import numpy as np
import pytest
import torch
import torch.nn.functional as F

from mytorch import nn
from helpers import assert_close, check_layer, tensor


@pytest.fixture
def rng():
    return np.random.default_rng(0)


@pytest.mark.parametrize("layer, torch_fn", [
    (nn.Identity(), lambda x: x * 1),
    (nn.Sigmoid(), torch.sigmoid),
    (nn.Tanh(), torch.tanh),
    (nn.ReLU(), torch.relu),
    (nn.GELU(), F.gelu),
    (nn.Swish(beta=1.0), F.silu),
    (nn.Softmax(), lambda x: x.softmax(-1)),
], ids=lambda v: type(v).__name__ if hasattr(v, "forward") else "")
def test_activation(layer, torch_fn, rng):
    check_layer(layer, torch_fn, rng.normal(size=(5, 4)))


@pytest.mark.parametrize("dim", [0, 1, 2, -1])
def test_softmax_any_dim(dim, rng):
    check_layer(nn.Softmax(dim), lambda x: x.softmax(dim), rng.normal(size=(2, 3, 4)))


def test_softmax_rejects_bad_dim_and_survives_large_values():
    with pytest.raises(ValueError):
        nn.Softmax(2).forward(np.zeros((2, 2)))
    assert_close(nn.Softmax().forward(np.array([[1000.0, 1000.0]])), np.array([[0.5, 0.5]]))


def test_swish_beta_gradient(rng):
    x, upstream = rng.normal(size=(5, 4)), rng.normal(size=(5, 4))
    layer, beta = nn.Swish(beta=1.7), tensor(1.7)
    layer.forward(x)
    layer.backward(upstream)
    x_t = torch.tensor(x)
    (x_t * torch.sigmoid(beta * x_t)).backward(torch.tensor(upstream))
    assert_close(layer.dLdbeta, beta.grad)


@pytest.mark.parametrize("shape", [(6, 4), (2, 3, 4)])
def test_linear(shape, rng):
    layer = nn.Linear(4, 3)
    layer.init_weights(rng.normal(size=(3, 4)), rng.normal(size=3))
    W, b = tensor(layer.W), tensor(layer.b)
    check_layer(layer, lambda x: F.linear(x, W, b), rng.normal(size=shape))
    assert_close(layer.dLdW, W.grad)
    assert_close(layer.dLdb, b.grad)


def test_flatten(rng):
    check_layer(nn.Flatten(), lambda x: x.flatten(1), rng.normal(size=(2, 3, 4)))


def test_mse_loss(rng):
    A, Y = rng.normal(size=(5, 3)), rng.normal(size=(5, 3))
    A_t, loss = tensor(A), nn.MSELoss()
    expected = F.mse_loss(A_t, torch.tensor(Y))
    expected.backward()
    assert_close(loss.forward(A, Y), expected)
    assert_close(loss.backward(), A_t.grad)


@pytest.mark.parametrize("soft", [False, True])
def test_cross_entropy_loss(soft, rng):
    A = rng.normal(size=(5, 3))
    Y = rng.dirichlet(np.ones(3), size=5) if soft else np.eye(3)[[0, 2, 1, 1, 0]]
    A_t, loss = tensor(A), nn.CrossEntropyLoss()
    expected = F.cross_entropy(A_t, torch.tensor(Y))
    expected.backward()
    assert_close(loss.forward(A, Y), expected)
    assert_close(loss.backward(), A_t.grad)


def test_cross_entropy_is_finite_for_extreme_logits():
    value = nn.CrossEntropyLoss().forward(np.array([[1000.0, 0.0]]), np.array([[0.0, 1.0]]))
    assert_close(value, np.array(1000.0))


@pytest.mark.parametrize("layer, reference, shape", [
    (nn.BatchNorm1d(4), torch.nn.BatchNorm1d(4, eps=1e-8), (6, 4)),
    (nn.BatchNorm2d(3), torch.nn.BatchNorm2d(3, eps=1e-5), (4, 3, 5, 5)),
], ids=["1d", "2d"])
def test_batchnorm(layer, reference, shape, rng):
    reference = reference.double()
    layer.BW = rng.normal(size=layer.BW.shape)
    layer.Bb = rng.normal(size=layer.Bb.shape)
    reference.weight.data = torch.tensor(layer.BW.ravel())
    reference.bias.data = torch.tensor(layer.Bb.ravel())

    check_layer(layer, reference, 3 * rng.normal(size=shape) + 2)
    assert_close(layer.dLdBW.ravel(), reference.weight.grad)
    assert_close(layer.dLdBb.ravel(), reference.bias.grad)
    assert_close(layer.running_M.ravel(), reference.running_mean)

    if isinstance(layer, nn.BatchNorm2d):  # BatchNorm1d tracks the biased variance
        assert_close(layer.running_V.ravel(), reference.running_var)
        reference.eval()
        x = rng.normal(size=shape)
        assert_close(layer.forward(x, eval=True), reference(torch.tensor(x)))


@pytest.mark.parametrize("layer, shape, eps, atol", [
    (nn.LayerNorm1d(4), (6, 4), 1e-8, 1e-6),
    (nn.LayerNorm2d((3, 5, 5)), (4, 3, 5, 5), 1e-5, 1e-5),  # computes in float32
], ids=["1d", "2d"])
def test_layernorm(layer, shape, eps, atol, rng):
    layer.gamma = rng.normal(size=layer.gamma.shape).astype("f")
    layer.beta = rng.normal(size=layer.beta.shape).astype("f")
    gamma, beta = tensor(layer.gamma[0]), tensor(layer.beta[0])

    x, upstream = rng.normal(size=shape), rng.normal(size=shape)
    x_t = tensor(x)
    out_t = F.layer_norm(x_t, shape[1:], gamma, beta, eps)
    out_t.backward(torch.tensor(upstream))

    np.testing.assert_allclose(layer.forward(x), out_t.detach(), atol=atol)
    np.testing.assert_allclose(layer.backward(upstream), x_t.grad, atol=atol)
    np.testing.assert_allclose(layer.dLdgamma[0], gamma.grad, atol=atol)
    np.testing.assert_allclose(layer.dLdbeta[0], beta.grad, atol=atol)


@pytest.mark.parametrize("cls, shape", [(nn.Dropout, (50, 40)), (nn.Dropout2d, (50, 40, 2, 2))])
def test_dropout(cls, shape):
    np.random.seed(0)
    layer, x = cls(p=0.25), np.ones(shape)
    out = layer.forward(x)
    assert set(np.unique(out)) == {0.0, 1 / 0.75}
    assert out.mean() == pytest.approx(1.0, abs=0.05)
    # The layer is linear given its mask, so its gradient is the same scaled mask.
    assert_close(layer.backward(np.ones(shape)), out)
    assert_close(layer.forward(x, eval=True), x)
    if cls is nn.Dropout2d:
        assert (out == out[:, :, :1, :1]).all()
