import numpy as np
import pytest
import torch
import torch.nn.functional as F

from mytorch.autograd import Autograd, gradcheck
from mytorch.autograd import functional as MF
from mytorch.autograd import nn
from helpers import assert_close, tensor


@pytest.fixture
def rng():
    np.random.seed(0)
    return np.random.default_rng(0)


def _check(function, backward, arrays):
    """Gradcheck one primitive under a random weighting of its output."""
    weights = np.random.default_rng(1).normal(size=function(*arrays).shape)

    def analytical(*inputs):
        engine = Autograd()
        engine.add_operation(list(inputs), function(*inputs), [None] * len(inputs), backward)
        engine.backward(weights)
        return [engine.gradient_buffer.get_param(x) for x in inputs]

    return gradcheck(analytical, lambda *inputs: (function(*inputs) * weights).sum(), arrays)


@pytest.mark.parametrize("shape_b", [(3, 4), (1, 4), (3, 1), (4,), (1,)])
@pytest.mark.parametrize("function, backward", [
    (np.add, MF.add_backward), (np.subtract, MF.sub_backward),
    (np.multiply, MF.mul_backward), (np.divide, MF.div_backward),
], ids=["add", "sub", "mul", "div"])
def test_binary_operations_with_broadcasting(function, backward, shape_b, rng):
    assert _check(function, backward, [rng.uniform(1, 2, (3, 4)), rng.uniform(1, 2, shape_b)])


@pytest.mark.parametrize("function, backward", [
    (lambda a: a.copy(), MF.identity_backward), (np.negative, MF.neg_backward),
    (np.log, MF.log_backward), (np.exp, MF.exp_backward), (np.tanh, MF.tanh_backward),
    (lambda a: np.maximum(0, a), MF.max_backward),
    (lambda a: a.T.copy(), MF.transpose_backward),
    (lambda a: a.sum(keepdims=True), MF.sum_backward),
    (lambda a: a.reshape(-1).copy(), MF.flatten_backward),
], ids=["identity", "neg", "log", "exp", "tanh", "relu", "transpose", "sum", "flatten"])
def test_unary_operations(function, backward, rng):
    assert _check(function, backward, [rng.uniform(0.5, 2, (3, 4))])


def test_matmul(rng):
    assert _check(np.matmul, MF.matmul_backward, [rng.normal(size=(3, 4)), rng.normal(size=(4, 2))])


def test_gradcheck_catches_a_wrong_gradient(rng):
    with pytest.raises(AssertionError, match="Gradient mismatch for input 0"):
        _check(np.exp, lambda grad, a: grad, [rng.normal(size=(2, 2))])


@pytest.mark.parametrize("name", ["Identity", "Sigmoid", "Tanh", "ReLU"])
def test_activation(name, rng):
    engine, x, upstream = Autograd(), rng.normal(size=(3, 4)), rng.normal(size=(3, 4))
    x_t = tensor(x)
    out_t = x_t * 1 if name == "Identity" else getattr(torch, name.lower())(x_t)
    out_t.backward(torch.tensor(upstream))
    assert_close(getattr(nn, name)(engine)(x), out_t)
    engine.backward(upstream)
    assert_close(engine.gradient_buffer.get_param(x), x_t.grad)


def test_identity_inside_a_network_does_not_double_the_gradient(rng):
    engine, x = Autograd(), rng.uniform(1, 2, size=(3, 4))
    out = nn.ReLU(engine)(nn.Identity(engine)(x))
    engine.backward(np.ones_like(out))
    assert_close(engine.gradient_buffer.get_param(x), np.ones_like(x))


@pytest.mark.parametrize("loss_name", ["MSELoss", "SoftmaxCrossEntropy"])
def test_mlp(loss_name, rng):
    engine = Autograd()
    first, act, second = nn.Linear(4, 6, engine), nn.Tanh(engine), nn.Linear(6, 3, engine)
    x, y = rng.normal(size=(5, 4)), np.eye(3)[[0, 1, 2, 1, 0]]
    params = [tensor(p) for p in (first.W, first.b, second.W, second.b)]
    x_t = tensor(x)
    h = torch.tanh(x_t @ params[0].T + params[1].T)
    reference = {"MSELoss": F.mse_loss, "SoftmaxCrossEntropy": F.cross_entropy}[loss_name]
    expected = reference(h @ params[2].T + params[3].T, torch.tensor(y))
    expected.backward()

    loss = getattr(nn, loss_name)(engine)
    assert_close(loss(y, second(act(first(x))))[0], expected)
    loss.backward()
    for grad, p in zip((first.dW, first.db, second.dW, second.db), params):
        assert_close(grad, p.grad)
    assert_close(engine.gradient_buffer.get_param(x), x_t.grad)


@pytest.mark.parametrize("factor", [1, 2])
@pytest.mark.parametrize("dims", [1, 2])
def test_conv_network(dims, factor, rng):
    engine = Autograd()
    cls, torch_conv = [(nn.Conv1d, F.conv1d), (nn.Conv2d, F.conv2d)][dims - 1]
    conv, flatten = cls(2, 3, 3, factor, engine), nn.Flatten(engine)
    inner = getattr(conv, f"conv{dims}d_stride1")
    x = rng.normal(size=(2, 2) + (7,) * dims)
    x_t, W, b = tensor(x), tensor(inner.W), tensor(inner.b)
    out_t = torch_conv(x_t, W, b, stride=factor).flatten(1)
    upstream = rng.normal(size=out_t.shape)
    out_t.backward(torch.tensor(upstream))

    assert_close(flatten(conv(x)), out_t)
    engine.backward(upstream)
    assert_close(engine.gradient_buffer.get_param(x), x_t.grad)
    assert_close(inner.dW, W.grad)
    assert_close(inner.db, b.grad)


def test_skip_connection_accumulates_both_paths(rng):
    """x feeds the linear layer and the addition, so its gradient has two terms."""
    engine = Autograd()
    linear, relu = nn.Linear(4, 4, engine), nn.ReLU(engine)
    x = rng.normal(size=(3, 4))
    x_t, W, b = tensor(x), tensor(linear.W), tensor(linear.b)
    (torch.relu(x_t @ W.T + b.T) + x_t).sum().backward()

    h = relu(linear(x))
    y = h + x
    engine.add_operation([h, x], y, [None, None], MF.add_backward)
    engine.backward(np.ones_like(y))
    assert_close(engine.gradient_buffer.get_param(x), x_t.grad)
    assert_close(linear.dW, W.grad)
    assert_close(linear.db, b.grad)


def test_conv_skip_connection(rng):
    engine, conv_args = Autograd(), (3, 2, 3)
    conv = nn.Conv1d_stride1(*conv_args, engine)
    A = rng.normal(size=(2, 3, 7))
    A_t, W = tensor(A), tensor(conv.W)
    Z_t = F.conv1d(A_t, W)
    (Z_t + A_t[:, :2, :5]).sum().backward()

    Z = conv(A)

    def add_slice_backward(grad, z, a):
        a_grad = np.zeros_like(a)
        a_grad[:, :2, :5] = grad
        return grad, a_grad

    Y = Z + A[:, :2, :5]
    engine.add_operation([Z, A], Y, [None, None], add_slice_backward)
    engine.backward(np.ones_like(Y))
    assert_close(engine.gradient_buffer.get_param(A), A_t.grad)
    assert_close(conv.dW, W.grad)


def test_layer_used_twice_accumulates(rng):
    engine = Autograd()
    linear, x = nn.Linear(4, 4, engine), rng.normal(size=(3, 4))
    W, b = tensor(linear.W), tensor(linear.b)
    h = torch.tensor(x) @ W.T + b.T
    (h @ W.T + b.T).sum().backward()
    engine.backward(np.ones_like(linear(linear(x))))
    assert_close(linear.dW, W.grad)
    assert_close(linear.db, b.grad)


def test_engine_guards(rng):
    engine, x = Autograd(), rng.normal(size=(2, 3))
    with pytest.raises(ValueError):
        engine.add_operation([x], x, [None, None], MF.identity_backward)
    with pytest.raises(KeyError):
        engine.gradient_buffer.get_param(x)
    engine.gradient_buffer.add_spot(x)
    with pytest.raises(ValueError):
        engine.gradient_buffer.add_spot(x.T)
    engine.zero_grad()
    assert not engine.gradient_buffer.memory and not engine.operation_list
