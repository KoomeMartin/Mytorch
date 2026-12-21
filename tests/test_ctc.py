from itertools import product

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from mytorch.autograd import gradcheck
from mytorch.decoding import BeamSearchDecoder, GreedySearchDecoder
from mytorch.nn import CTC, CTCLoss, Softmax
from helpers import assert_close, tensor


def _batch(seed, blank=0):
    rng = np.random.default_rng(seed)
    probs = rng.dirichlet(np.ones(5), size=(12, 3))
    symbols = [s for s in range(5) if s != blank]
    # Repeated symbols force a blank between them, the case skips must exclude.
    target = np.array([[0, 0, 1, 2], [3, 1, 0, 0], [2, 2, 2, 0]])
    return probs, np.array(symbols)[target], np.array([12, 10, 11]), np.array([4, 2, 3])


def _torch_grad(probs, target, input_lengths, target_lengths, blank):
    """
    Gradient for the logits. PyTorch's CTC backward assumes that its input came from
    a log-softmax, so its gradient for the probabilities themselves is not usable.
    """
    logits = tensor(np.log(probs))
    F.ctc_loss(logits.log_softmax(-1), torch.tensor(target), torch.tensor(input_lengths),
               torch.tensor(target_lengths), blank=blank, reduction="sum").backward()
    return logits.grad


def _our_grad(loss, probs):
    softmax = Softmax()
    assert_close(softmax.forward(np.log(probs)), probs)
    return softmax.backward(loss.backward())


@pytest.mark.parametrize("blank", [0, 4])
def test_ctc_gradient_matches_torch(blank):
    batch, loss = _batch(0, blank), CTCLoss(BLANK=blank)
    loss(*batch)
    assert_close(_our_grad(loss, batch[0]), _torch_grad(*batch, blank))


def test_ctc_loss_can_be_reused():
    loss = CTCLoss()
    loss(*_batch(0))
    batch = _batch(1)
    loss(*batch)
    assert_close(_our_grad(loss, batch[0]), _torch_grad(*batch, 0))


def test_ctc_posteriors_stay_normalised_on_long_inputs():
    probs = np.random.default_rng(0).dirichlet(np.ones(5), size=(80, 1))
    batch, loss = (probs, np.array([[1, 2, 3, 4]]), np.array([80]), np.array([4])), CTCLoss()
    loss(*batch)
    assert_close(loss.gammas[0].sum(axis=1), np.ones(80))
    assert_close(_our_grad(loss, probs), _torch_grad(*batch, 0))


def test_ctc_gradient_for_probabilities_by_finite_differences():
    probs, target, input_lengths, target_lengths = _batch(0)
    ctc, loss = CTC(), CTCLoss()

    def negative_log_likelihood(y):
        total = 0.0
        for n in range(y.shape[1]):
            symbols, skip = ctc.extend_target_with_blank(target[n, :target_lengths[n]])
            alpha = ctc.get_forward_probs(y[:input_lengths[n], n], symbols, skip)
            total -= np.log(alpha[-1, -2:].sum())
        return total

    def analytical(y):
        loss(y, target, input_lengths, target_lengths)
        return [loss.backward()]

    assert gradcheck(analytical, negative_log_likelihood, [probs], eps=1e-6)


def test_ctc_forward_probability_matches_torch():
    probs, target, input_lengths, target_lengths = _batch(0)
    ctc = CTC()
    y = probs[:input_lengths[0], 0]
    symbols, skip = ctc.extend_target_with_blank(target[0, :target_lengths[0]])
    alpha = ctc.get_forward_probs(y, symbols, skip)
    expected = F.ctc_loss(torch.tensor(y).log(), torch.tensor(target[0]),
                          torch.tensor(len(y)), torch.tensor(4), reduction="sum")
    assert_close(-np.log(alpha[-1, -2:].sum()), expected)


def test_ctc_loss_is_expected_divergence():
    probs, target, input_lengths, target_lengths = _batch(0)
    loss = CTCLoss()
    value = loss(probs, target, input_lengths, target_lengths)
    expected = 0.0
    for n, (gamma, symbols) in enumerate(zip(loss.gammas, loss.extended_symbols)):
        assert_close(gamma.sum(axis=1), np.ones(len(gamma)))
        expected -= (gamma * np.log(probs[:len(gamma), n][:, symbols])).sum() / 3
    assert value == pytest.approx(expected)


def _collapse(path, symbols):
    out, previous = "", 0
    for s in path:
        if s != 0 and s != previous:
            out += symbols[s - 1]
        previous = s
    return out


def test_beam_search_with_a_full_beam_is_exact():
    symbols, T = ["a", "b"], 5
    y = np.random.default_rng(0).dirichlet(np.ones(3), size=T).T[:, :, None]
    expected = {}
    for path in product(range(3), repeat=T):
        text = _collapse(path, symbols)
        score = np.prod([y[s, t, 0] for t, s in enumerate(path)])
        expected[text] = expected.get(text, 0) + score

    best, scores = BeamSearchDecoder(symbols, beam_width=1000).decode(y)
    assert best == max(expected, key=expected.get)
    assert scores.keys() == expected.keys()
    for text, score in expected.items():
        assert scores[text] == pytest.approx(score)


def test_beam_search_can_beat_greedy():
    # Every frame prefers the blank, yet "a" wins once its paths are summed.
    y = np.array([[0.6, 0.6], [0.4, 0.4]])[:, :, None]
    text, prob = GreedySearchDecoder(["a"]).decode(y)
    assert (text, prob) == ("", pytest.approx(0.36))
    best, scores = BeamSearchDecoder(["a"], beam_width=2).decode(y)
    assert best == "a" and scores["a"] == pytest.approx(0.64)


def test_greedy_merges_repeats_but_keeps_blank_separated_ones():
    path = [1, 1, 0, 1, 2, 2]
    y = np.full((3, 6, 1), 0.1)
    y[path, range(6), 0] = 0.8
    text, prob = GreedySearchDecoder(["a", "b"]).decode(y)
    assert text == "aab" and prob == pytest.approx(0.8**6)
