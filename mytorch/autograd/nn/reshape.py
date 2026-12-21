from ..functional import (
    downsampling1d_backward,
    downsampling2d_backward,
    flatten_backward,
)


class _Reshape:
    def __init__(self, autograd_engine):
        self.autograd_engine = autograd_engine

    def __call__(self, A):
        return self.forward(A)

    def _record(self, A, Z, backward_operation):
        # A view shares its address with its base, and the gradient buffer is keyed
        # by address, so every result here has to be a copy.
        Z = Z.copy()
        self.autograd_engine.add_operation(
            inputs=[A],
            output=Z,
            gradients_to_update=[None],
            backward_operation=backward_operation,
        )
        return Z


class Flatten(_Reshape):
    def forward(self, A):
        return self._record(A, A.reshape(A.shape[0], -1), flatten_backward)


class Downsample1d(_Reshape):
    def __init__(self, downsampling_factor, autograd_engine):
        super().__init__(autograd_engine)
        self.downsampling_factor = downsampling_factor

    def forward(self, A):
        k = self.downsampling_factor

        def backward(grad, x):
            return downsampling1d_backward(grad, x, k)

        return self._record(A, A[:, :, ::k], backward)


class Downsample2d(_Reshape):
    def __init__(self, downsampling_factor, autograd_engine):
        super().__init__(autograd_engine)
        self.downsampling_factor = downsampling_factor

    def forward(self, A):
        k = self.downsampling_factor

        def backward(grad, x):
            return downsampling2d_backward(grad, x, k)

        return self._record(A, A[:, :, ::k, ::k], backward)
