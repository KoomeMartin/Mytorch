import numpy as np


def gradcheck(f, scalar_f, inputs, eps=1e-5, atol=1e-4, rtol=1e-3):
    """
    Compare analytical gradients with centred finite differences.

    Each input element is nudged by ``eps`` in both directions, and
    ``(f(x + eps) - f(x - eps)) / (2 eps)`` is compared with the analytical value.

    :param f: called as ``f(*inputs)``; returns the analytical gradients, one array
        per input
    :param scalar_f: called as ``scalar_f(*inputs)``; runs only the forward pass and
        returns the scalar loss
    :param inputs: float arrays to differentiate with respect to
    :param eps: use about 1e-5 for float64 and 1e-3 for float32
    :return: True, or raises AssertionError that describes the worst mismatch
    """
    analytical_grads = f(*inputs)
    perturbed = [np.array(x, copy=True) for x in inputs]

    for i, (x, analytical) in enumerate(zip(perturbed, analytical_grads)):
        numerical = np.zeros(x.shape)
        for index in np.ndindex(x.shape):
            original = x[index]
            x[index] = original + eps
            f_plus = _to_float(scalar_f(*perturbed))
            x[index] = original - eps
            f_minus = _to_float(scalar_f(*perturbed))
            x[index] = original
            numerical[index] = (f_plus - f_minus) / (2 * eps)

        if not np.allclose(analytical, numerical, atol=atol, rtol=rtol):
            difference = np.abs(analytical - numerical)
            worst = np.unravel_index(np.argmax(difference), difference.shape)
            raise AssertionError(
                f"Gradient mismatch for input {i} at index {worst}: "
                f"analytical {analytical[worst]}, numerical {numerical[worst]}, "
                f"absolute difference {difference[worst]:.3e}")
    return True


def _to_float(value):
    return float(np.asarray(value).squeeze())
