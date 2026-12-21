import numpy as np

# Every attribute name that a MyTorch layer uses for a learnable parameter.
PARAMETER_NAMES = (
    "W", "b",                                  # linear and convolution
    "BW", "Bb",                                # batch norm
    "gamma", "beta",                           # layer norm; beta is also Swish's
    "W_ih", "W_hh", "b_ih", "b_hh",            # RNN cell
    "Wrx", "Wzx", "Wnx", "Wrh", "Wzh", "Wnh",  # GRU cell
    "brx", "bzx", "bnx", "brh", "bzh", "bnh",
)


def find_parameters(module, _seen=None):
    """
    List ``(layer, parameter name, gradient name)`` for a model, layer or list.

    The gradient of ``W`` is called ``dLdW`` in ``mytorch.nn`` and ``dW`` in the
    recurrent cells and in ``mytorch.autograd.nn``, so both spellings are tried.
    """
    seen = set() if _seen is None else _seen
    if id(module) in seen:
        return []
    seen.add(id(module))

    if isinstance(module, (list, tuple)):
        children = module
        found = []
    else:
        children = vars(module).values()
        found = [
            (module, name, grad_name)
            for name in PARAMETER_NAMES
            for grad_name in (f"dLd{name}", f"d{name}")
            if hasattr(module, name) and hasattr(module, grad_name)
        ]

    for child in children:
        if isinstance(child, (list, tuple)) or callable(getattr(child, "forward", None)):
            found += find_parameters(child, seen)
    return found


class Optimizer:
    def __init__(self, model, lr):
        self.lr = lr
        self.params = find_parameters(model)
        if not self.params:
            raise ValueError("the model has no learnable parameters")

    def _zeros(self):
        """One zero-filled state array per parameter."""
        return [np.zeros(np.shape(getattr(layer, name))) for layer, name, _ in self.params]

    def zero_grad(self):
        """Needed for layers that accumulate: recurrent cells and autograd layers."""
        for layer, _, grad_name in self.params:
            setattr(layer, grad_name, np.zeros(np.shape(getattr(layer, grad_name))))

    def step(self):
        raise NotImplementedError
