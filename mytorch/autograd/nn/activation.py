import numpy as np

from ..functional import (
    add_backward,
    div_backward,
    exp_backward,
    identity_backward,
    max_backward,
    neg_backward,
    tanh_backward,
)


class Activation:
    """Base class. ``state`` holds the most recent output."""

    def __init__(self, autograd_engine):
        self.state = None
        self.autograd_engine = autograd_engine

    def __call__(self, x):
        return self.forward(x)

    def forward(self, x):
        raise NotImplementedError

    def _record(self, inputs, output, backward_operation):
        self.autograd_engine.add_operation(
            inputs=inputs,
            output=output,
            gradients_to_update=[None] * len(inputs),
            backward_operation=backward_operation,
        )
        return output


class Identity(Activation):
    def forward(self, x):
        # A copy, because the engine identifies arrays by address: returning x
        # itself would make the output and the input share one gradient.
        self.state = self._record([x], x.copy(), identity_backward)
        return self.state


class Sigmoid(Activation):
    """Composed of four primitives: negate, exponentiate, add one, take the reciprocal."""

    def forward(self, x):
        negated = self._record([x], -x, neg_backward)
        exponential = self._record([negated], np.exp(negated), exp_backward)

        one = np.ones_like(exponential)
        denominator = self._record([one, exponential], one + exponential, add_backward)

        one = np.ones_like(denominator)
        self.state = self._record([one, denominator], one / denominator, div_backward)
        return self.state


class Tanh(Activation):
    def forward(self, x):
        self.state = self._record([x], np.tanh(x), tanh_backward)
        return self.state


class ReLU(Activation):
    def forward(self, x):
        self.state = self._record([x], np.maximum(0, x), max_backward)
        return self.state
