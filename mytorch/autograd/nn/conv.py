import numpy as np

from ..functional import conv1d_stride1_backward, conv2d_stride1_backward
from .reshape import Downsample1d, Downsample2d


class _ConvStride1:
    """Parameters and tape recording shared by the 1-d and 2-d stride-1 layers."""

    def __init__(self, weight_shape, autograd_engine, weight_init_fn, bias_init_fn):
        self.out_channel, self.in_channel, self.kernel_size = weight_shape[:3]
        self.autograd_engine = autograd_engine
        if weight_init_fn is None:
            self.W = np.random.normal(0, 1.0, weight_shape)
        else:
            self.W = weight_init_fn(*weight_shape)
        if bias_init_fn is None:
            self.b = np.zeros(self.out_channel)
        else:
            self.b = bias_init_fn(self.out_channel)
        self.dW = np.zeros(self.W.shape)
        self.db = np.zeros(self.b.shape)

    def __call__(self, A):
        return self.forward(A)

    def _record(self, A, Z, backward_operation):
        self.autograd_engine.add_operation(
            inputs=[A, self.W, self.b],
            output=Z,
            gradients_to_update=[None, self.dW, self.db],
            backward_operation=backward_operation,
        )
        return Z


class Conv1d_stride1(_ConvStride1):
    def __init__(self, in_channel, out_channel, kernel_size, autograd_engine,
                 weight_init_fn=None, bias_init_fn=None):
        super().__init__((out_channel, in_channel, kernel_size),
                         autograd_engine, weight_init_fn, bias_init_fn)

    def forward(self, A):
        k = self.kernel_size
        length = A.shape[2] - k + 1
        Z = np.empty((A.shape[0], self.out_channel, length))
        for i in range(length):
            Z[:, :, i] = np.einsum("nck,ock->no", A[:, :, i:i + k], self.W) + self.b
        return self._record(A, Z, conv1d_stride1_backward)


class Conv2d_stride1(_ConvStride1):
    def __init__(self, in_channel, out_channel, kernel_size, autograd_engine,
                 weight_init_fn=None, bias_init_fn=None):
        super().__init__((out_channel, in_channel, kernel_size, kernel_size),
                         autograd_engine, weight_init_fn, bias_init_fn)

    def forward(self, A):
        k = self.kernel_size
        height, width = A.shape[2] - k + 1, A.shape[3] - k + 1
        Z = np.empty((A.shape[0], self.out_channel, height, width))
        for i in range(height):
            for j in range(width):
                patch = A[:, :, i:i + k, j:j + k]
                Z[:, :, i, j] = np.einsum("nchw,ochw->no", patch, self.W) + self.b
        return self._record(A, Z, conv2d_stride1_backward)


class Conv1d:
    """A stride-1 convolution followed by downsampling, both on the tape."""

    def __init__(self, in_channel, out_channel, kernel_size, downsampling_factor,
                 autograd_engine, weight_init_fn=None, bias_init_fn=None):
        self.conv1d_stride1 = Conv1d_stride1(
            in_channel, out_channel, kernel_size, autograd_engine, weight_init_fn, bias_init_fn)
        self.downsample1d = Downsample1d(downsampling_factor, autograd_engine)

    def __call__(self, A):
        return self.forward(A)

    def forward(self, A):
        return self.downsample1d.forward(self.conv1d_stride1.forward(A))


class Conv2d:
    """A stride-1 convolution followed by downsampling, both on the tape."""

    def __init__(self, in_channel, out_channel, kernel_size, downsampling_factor,
                 autograd_engine, weight_init_fn=None, bias_init_fn=None):
        self.conv2d_stride1 = Conv2d_stride1(
            in_channel, out_channel, kernel_size, autograd_engine, weight_init_fn, bias_init_fn)
        self.downsample2d = Downsample2d(downsampling_factor, autograd_engine)

    def __call__(self, A):
        return self.forward(A)

    def forward(self, A):
        return self.downsample2d.forward(self.conv2d_stride1.forward(A))
