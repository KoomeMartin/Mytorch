"""Connectionist temporal classification, computed with the forward-backward algorithm."""

import numpy as np


class CTC:
    """
    The dynamic programs behind the CTC loss, for one sequence at a time.

    T is the input length and S = 2 * target_len + 1 is the length of the target
    after a blank is placed around every symbol. Probabilities are multiplied
    directly in float64 rather than in log space, so inputs of several hundred frames
    can underflow to zero.
    """

    def __init__(self, BLANK=0):
        self.BLANK = BLANK

    def extend_target_with_blank(self, target):
        """
        ``[B, IY, IY, F]`` becomes ``[-, B, -, IY, -, IY, -, F, -]``.

        ``skip_connect[i]`` is 1 where the path may jump from i - 2 straight to i,
        which is allowed only between two different symbols.
        """
        extended_symbols = [self.BLANK]
        for symbol in target:
            extended_symbols += [symbol, self.BLANK]

        S = len(extended_symbols)
        skip_connect = np.zeros(S, dtype=int)
        for i in range(2, S):
            if (extended_symbols[i] != self.BLANK
                    and extended_symbols[i] != extended_symbols[i - 2]):
                skip_connect[i] = 1
        return np.array(extended_symbols), skip_connect

    def get_forward_probs(self, probs, extended_symbols, skip_connect):
        """alpha[t, s]: probability of all path prefixes that end at s at time t."""
        S, T = len(extended_symbols), len(probs)
        alpha = np.zeros((T, S))
        alpha[0, 0] = probs[0, extended_symbols[0]]
        alpha[0, 1] = probs[0, extended_symbols[1]]

        for t in range(1, T):
            alpha[t, 0] = alpha[t - 1, 0] * probs[t, extended_symbols[0]]
            for i in range(1, S):
                total = alpha[t - 1, i] + alpha[t - 1, i - 1]
                if skip_connect[i]:
                    total += alpha[t - 1, i - 2]
                alpha[t, i] = total * probs[t, extended_symbols[i]]
        return alpha

    def get_backward_probs(self, probs, extended_symbols, skip_connect):
        """beta[t, s]: probability of all path suffixes after time t, starting from s."""
        S, T = len(extended_symbols), len(probs)
        beta = np.zeros((T, S))
        beta[T - 1, S - 1] = 1
        beta[T - 1, S - 2] = 1

        for t in range(T - 2, -1, -1):
            for i in range(S):
                total = beta[t + 1, i] * probs[t + 1, extended_symbols[i]]
                if i + 1 < S:
                    total += beta[t + 1, i + 1] * probs[t + 1, extended_symbols[i + 1]]
                if i + 2 < S and skip_connect[i + 2]:
                    total += beta[t + 1, i + 2] * probs[t + 1, extended_symbols[i + 2]]
                beta[t, i] = total
        return beta

    def get_posterior_probs(self, alpha, beta):
        """gamma[t, s]: probability of being at s at time t, given the target."""
        gamma = alpha * beta
        total = gamma.sum(axis=1, keepdims=True)
        # The total is P(target), which is tiny for long inputs, so adding a constant
        # to avoid dividing by zero would wipe out the posteriors. Test for it instead.
        return np.divide(gamma, total, out=np.zeros_like(gamma), where=total > 0)


class CTCLoss:
    """
    CTC loss on per-frame probabilities of shape ``(T, N, num_symbols)``.

    ``forward`` returns the expected divergence, ``-sum gamma * log(y)``, averaged
    over the batch. This is not the number ``torch.nn.CTCLoss`` reports, which is
    ``-log P(target)``. ``backward`` returns ``-gamma / y``, which is the gradient
    of ``-log P(target)`` summed over the batch.
    """

    def __init__(self, BLANK=0):
        self.BLANK = BLANK
        self.ctc = CTC(BLANK)

    def __call__(self, probs, target, input_lengths, target_lengths):
        return self.forward(probs, target, input_lengths, target_lengths)

    def forward(self, probs, target, input_lengths, target_lengths):
        """
        :param probs: per-frame symbol probabilities, ``(T, N, num_symbols)``
        :param target: padded target indices, ``(N, max_target_len)``
        :param input_lengths: ``(N,)``
        :param target_lengths: ``(N,)``
        """
        self.probs = probs
        self.gammas = []
        self.extended_symbols = []

        batch_size = target.shape[0]
        total_loss = 0.0
        for n in range(batch_size):
            y = probs[:input_lengths[n], n]
            symbols, skip = self.ctc.extend_target_with_blank(target[n, :target_lengths[n]])

            alpha = self.ctc.get_forward_probs(y, symbols, skip)
            beta = self.ctc.get_backward_probs(y, symbols, skip)
            gamma = self.ctc.get_posterior_probs(alpha, beta)

            self.gammas.append(gamma)
            self.extended_symbols.append(symbols)
            total_loss -= np.sum(gamma * np.log(y[:, symbols]))
        return total_loss / batch_size

    def backward(self):
        """Return the gradient for ``probs``, with zeros beyond each input length."""
        dY = np.zeros_like(self.probs)
        for n, (gamma, symbols) in enumerate(zip(self.gammas, self.extended_symbols)):
            # A symbol can occur several times in the target; its terms add up.
            for t in range(gamma.shape[0]):
                for s, symbol in enumerate(symbols):
                    dY[t, n, symbol] -= gamma[t, s] / self.probs[t, n, symbol]
        return dY
