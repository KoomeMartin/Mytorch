import numpy as np
import pytest
import torch
import torch.nn.functional as F

from models import (
    CNN,
    MLP4,
    CNN_DistributedScanningMLP,
    CNN_SimpleScanningMLP,
    ResBlock,
)
from mytorch.nn import CrossEntropyLoss, ReLU, Tanh
from helpers import assert_close, check_layer, tensor


@pytest.fixture
def rng():
    np.random.seed(0)
    return np.random.default_rng(0)


def test_mlp4(rng):
    model, params = MLP4(), []
    for layer in model.layers[::2]:
        layer.init_weights(rng.normal(size=layer.W.shape), np.abs(rng.normal(size=layer.b.shape)))
        params.append((tensor(layer.W), tensor(layer.b)))

    def reference(x):
        for W, b in params:
            x = torch.relu(F.linear(x, W, b))
        return x

    check_layer(model, reference, rng.normal(size=(5, 2)))
    for layer, (W, b) in zip(model.layers[::2], params):
        assert_close(layer.dLdW, W.grad)
        assert_close(layer.dLdb, b.grad)


def test_cnn(rng):
    model = CNN(20, 3, [4, 5], [3, 4], [2, 1], 6, [Tanh(), ReLU()],
                lambda *s: rng.normal(size=s), lambda n: rng.normal(size=n),
                lambda *s: rng.normal(size=s), CrossEntropyLoss(), lr=0.1)
    convs = [c.conv1d_stride1 for c in model.convolutional_layers]
    params = [(tensor(l.W), tensor(l.b)) for l in convs + [model.linear_layer]]
    x, labels = rng.normal(size=(4, 3, 20)), np.eye(6)[[0, 3, 5, 1]]

    x_t = tensor(x)
    h = torch.tanh(F.conv1d(x_t, *params[0], stride=2))
    h = torch.relu(F.conv1d(h, *params[1]))
    out_t = F.linear(h.flatten(1), *params[2])
    loss_t = F.cross_entropy(out_t, torch.tensor(labels))
    loss_t.backward()

    assert_close(model.forward(x), out_t)
    assert_close(model.backward(labels), x_t.grad)
    assert_close(model.loss, loss_t)
    before = model.linear_layer.W
    model.step()
    assert_close(model.linear_layer.W, before - 0.1 * params[2][0].grad.numpy())


@pytest.mark.parametrize("args", [(3, 4, 3, 3, 1), (3, 3, 1, 1, 0)], ids=["conv", "identity"])
def test_resblock(args, rng):
    block = ResBlock(*args)
    in_channels, out_channels, kernel, stride, padding = args

    def conv_bn(ours):
        conv, bn = ours.layers
        weight = torch.tensor(conv.conv2d_stride1.W)

        def apply(x):
            x = F.conv2d(x, weight, stride=conv.stride, padding=conv.pad)
            return F.batch_norm(x, None, None, training=True, eps=bn.eps)
        return apply

    main_1, main_2 = conv_bn(block.conv_block[0]), conv_bn(block.conv_block[2])
    shortcut = conv_bn(block.residual_connection) if args[2] != 1 else (lambda x: x)
    check_layer(block, lambda x: torch.relu(main_2(torch.relu(main_1(x))) + shortcut(x)),
                rng.normal(size=(4, in_channels, 7, 7)))


def _scan(weights, x):
    """Slide the MLP over x of shape (N, 24, T) the slow, obvious way."""
    outputs = []
    for t in range(0, x.shape[2] - 8 + 1, 4):
        h = x[:, :, t:t + 8].transpose(0, 2, 1).reshape(len(x), -1)
        h = np.maximum(0, h @ weights[0])
        h = np.maximum(0, h @ weights[1])
        outputs.append(h @ weights[2])
    return np.stack(outputs, axis=2).reshape(len(x), -1)


def test_simple_scanning_mlp(rng):
    weights = [rng.normal(size=s) for s in [(192, 8), (8, 16), (16, 4)]]
    model, x = CNN_SimpleScanningMLP(), rng.normal(size=(2, 24, 32))
    model.init_weights(weights)
    assert_close(model.forward(x), _scan(weights, x))


def test_distributed_scanning_mlp(rng):
    # Repeat one small block along the diagonal so parts of the window share weights.
    weights = [np.kron(np.eye(4), rng.normal(size=(48, 2))),
               np.kron(np.eye(2), rng.normal(size=(4, 8))),
               rng.normal(size=(16, 4))]
    model, x = CNN_DistributedScanningMLP(), rng.normal(size=(2, 24, 32))
    model.init_weights(weights)
    assert_close(model.forward(x), _scan(weights, x))
