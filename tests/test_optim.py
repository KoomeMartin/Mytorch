import numpy as np
import pytest
import torch
import torch.nn.functional as F

from models import MLP, ResBlock, RNNPhonemeClassifier
from mytorch import nn
from mytorch.optim import SGD, Adam, AdamW
from mytorch.optim.optimizer import find_parameters
from helpers import assert_close, tensor


@pytest.mark.parametrize("ours, reference", [
    (lambda m: SGD(m, lr=0.1), lambda p: torch.optim.SGD(p, lr=0.1)),
    (lambda m: SGD(m, lr=0.1, momentum=0.9), lambda p: torch.optim.SGD(p, lr=0.1, momentum=0.9)),
    (lambda m: Adam(m, lr=0.01), lambda p: torch.optim.Adam(p, lr=0.01)),
    (lambda m: AdamW(m, lr=0.01, weight_decay=0.1),
     lambda p: torch.optim.AdamW(p, lr=0.01, weight_decay=0.1)),
], ids=["SGD", "SGD-momentum", "Adam", "AdamW"])
def test_optimizer_matches_torch_over_many_steps(ours, reference):
    rng = np.random.default_rng(0)
    model, params = MLP([3, 8, 2]), []
    for layer in model.layers[::2]:
        layer.init_weights(rng.normal(size=layer.W.shape), rng.normal(size=layer.b.shape))
        params += [tensor(layer.W), tensor(layer.b)]
    x, y = rng.normal(size=(16, 3)), rng.normal(size=(16, 2))
    optimizer, optimizer_t, loss = ours(model), reference(params), nn.MSELoss()

    for _ in range(20):
        loss.forward(model.forward(x), y)
        model.backward(loss.backward())
        optimizer.step()

        h = torch.relu(F.linear(torch.tensor(x), params[0], params[1]))
        out = torch.relu(F.linear(h, params[2], params[3]))
        optimizer_t.zero_grad()
        F.mse_loss(out, torch.tensor(y)).backward()
        optimizer_t.step()

    for i, layer in enumerate(model.layers[::2]):
        assert_close(layer.W, params[2 * i])
        assert_close(layer.b, params[2 * i + 1])


def test_parameters_are_found_in_nested_models():
    # Three ConvBN blocks, each with W, b, BW and Bb.
    assert len(find_parameters(ResBlock(3, 4, 3))) == 12
    # Two RNN cells with four parameters each, plus W and b of the output layer.
    assert len(find_parameters(RNNPhonemeClassifier(3, 4, 2))) == 10
    assert len(find_parameters(nn.GRUCell(3, 4))) == 12
    assert len(find_parameters([nn.Swish(), nn.LayerNorm1d(3)])) == 3
    shared = nn.Linear(2, 2)
    assert len(find_parameters([shared, shared])) == 2


def test_model_without_parameters_is_rejected():
    with pytest.raises(ValueError):
        SGD([nn.ReLU()])


def test_zero_grad_clears_accumulated_gradients():
    cell = nn.GRUCell(3, 4)
    optimizer = SGD(cell)
    cell(np.ones(3), np.ones(4))
    cell.backward(np.ones(4))
    assert np.abs(cell.dWrx).sum() > 0
    optimizer.zero_grad()
    assert all(np.abs(getattr(cell, g)).sum() == 0 for _, _, g in optimizer.params)
