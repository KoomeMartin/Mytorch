import numpy as np
import pytest
import torch

from models import CharacterPredictor, RNNPhonemeClassifier, inference
from mytorch import nn
from helpers import assert_close, tensor


@pytest.fixture
def rng():
    np.random.seed(0)
    return np.random.default_rng(0)


def test_rnn_classifier_bptt(rng):
    N, T, D, H, C = 4, 6, 3, 5, 2
    model = RNNPhonemeClassifier(D, H, C, num_layers=2)
    model.output_layer.init_weights(rng.normal(size=(C, H)), rng.normal(size=C))

    reference = torch.nn.RNN(D, H, num_layers=2, batch_first=True).double()
    for i, cell in enumerate(model.rnn):
        getattr(reference, f"weight_ih_l{i}").data = torch.tensor(cell.W_ih)
        getattr(reference, f"weight_hh_l{i}").data = torch.tensor(cell.W_hh)
        getattr(reference, f"bias_ih_l{i}").data = torch.tensor(cell.b_ih)
        getattr(reference, f"bias_hh_l{i}").data = torch.tensor(cell.b_hh)
    W, b = tensor(model.output_layer.W), tensor(model.output_layer.b)

    x, h_0, upstream = rng.normal(size=(N, T, D)), rng.normal(size=(2, N, H)), rng.normal(size=(N, C))
    h_t = tensor(h_0)
    out_t = reference(torch.tensor(x), h_t)[0][:, -1] @ W.T + b
    out_t.backward(torch.tensor(upstream))

    # An earlier forward pass must not leak into this one, nor may h_0 be modified.
    model.forward(rng.normal(size=(N, T, D)))
    h_before = h_0.copy()
    assert_close(model.forward(x, h_0), out_t)
    assert_close(h_0, h_before)

    # RNN gradients are averaged over the batch by convention, hence the factor N.
    assert_close(model.backward(upstream) * N, h_t.grad)
    for i, cell in enumerate(model.rnn):
        assert_close(cell.dW_ih * N, getattr(reference, f"weight_ih_l{i}").grad)
        assert_close(cell.dW_hh * N, getattr(reference, f"weight_hh_l{i}").grad)
        assert_close(cell.db_ih * N, getattr(reference, f"bias_ih_l{i}").grad)
        assert_close(cell.db_hh * N, getattr(reference, f"bias_hh_l{i}").grad)
    assert_close(model.output_layer.dLdW, W.grad)


def _torch_gru(cell):
    reference = torch.nn.GRUCell(cell.d, cell.h).double()
    reference.weight_ih.data = torch.tensor(np.vstack([cell.Wrx, cell.Wzx, cell.Wnx]))
    reference.weight_hh.data = torch.tensor(np.vstack([cell.Wrh, cell.Wzh, cell.Wnh]))
    reference.bias_ih.data = torch.tensor(np.concatenate([cell.brx, cell.bzx, cell.bnx]))
    reference.bias_hh.data = torch.tensor(np.concatenate([cell.brh, cell.bzh, cell.bnh]))
    return reference


def test_gru_cell(rng):
    cell = nn.GRUCell(3, 4)
    reference = _torch_gru(cell)
    x, h, upstream = rng.normal(size=3), rng.normal(size=4), rng.normal(size=4)
    x_t, h_t = tensor(x), tensor(h)
    out_t = reference(x_t, h_t)
    out_t.backward(torch.tensor(upstream))

    assert_close(cell(x, h), out_t)
    dx, dh = cell.backward(upstream)
    assert_close(dx, x_t.grad)
    assert_close(dh, h_t.grad)
    assert_close(np.vstack([cell.dWrx, cell.dWzx, cell.dWnx]), reference.weight_ih.grad)
    assert_close(np.vstack([cell.dWrh, cell.dWzh, cell.dWnh]), reference.weight_hh.grad)
    assert_close(np.concatenate([cell.dbrx, cell.dbzx, cell.dbnx]), reference.bias_ih.grad)
    assert_close(np.concatenate([cell.dbrh, cell.dbzh, cell.dbnh]), reference.bias_hh.grad)


def test_char_predictor(rng):
    net = CharacterPredictor(3, 4, 5)
    reference, h, expected = _torch_gru(net.gru), torch.zeros(4).double(), []
    inputs = rng.normal(size=(6, 3))
    for x in torch.tensor(inputs):
        h = reference(x, h)
        expected.append(torch.tensor(net.projection.W) @ h)
    assert_close(inference(net, inputs), torch.stack(expected))
