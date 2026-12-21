"""
Convolutions built by composition.

Only the stride-1 layers contain convolution arithmetic. A strided convolution is
a stride-1 convolution followed by downsampling, and a transposed convolution is
zero-insertion upsampling followed by a stride-1 convolution.

The gradients are convolutions too: dL/dW correlates the input with dL/dZ, and
dL/dA correlates the zero-padded dL/dZ with the flipped kernel.
"""

import numpy as np

from .resampling import Downsample1d, Downsample2d, Upsample1d, Upsample2d


class Conv1d_stride1:
    """Input ``(N, C_in, W)``, kernel ``(C_out, C_in, K)``, output ``(N, C_out, W - K + 1)``."""

    def __init__(self, in_channels, out_channels, kernel_size,
                 weight_init_fn=None, bias_init_fn=None):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size

        shape = (out_channels, in_channels, kernel_size)
        self.W = np.random.normal(0, 1.0, shape) if weight_init_fn is None else weight_init_fn(*shape)
        self.b = np.zeros(out_channels) if bias_init_fn is None else bias_init_fn(out_channels)
        self.dLdW = np.zeros(self.W.shape)
        self.dLdb = np.zeros(self.b.shape)

    def forward(self, A):
        self.A = A
        K = self.kernel_size
        N, _, W_in = A.shape
        W_out = W_in - K + 1

        Z = np.zeros((N, self.out_channels, W_out), dtype=A.dtype)
        for i in range(W_out):
            Z[:, :, i] = np.tensordot(A[:, :, i:i + K], self.W, axes=([1, 2], [1, 2]))
        return Z + self.b.reshape(1, -1, 1)

    def backward(self, dLdZ):
        K = self.kernel_size
        W_in = self.A.shape[2]
        W_out = dLdZ.shape[2]

        self.dLdb = np.sum(dLdZ, axis=(0, 2))
        self.dLdW = np.zeros(self.W.shape, dtype=self.W.dtype)
        for k in range(K):
            self.dLdW[:, :, k] = np.tensordot(dLdZ, self.A[:, :, k:k + W_out], axes=([0, 2], [0, 2]))

        dLdZ_pad = np.pad(dLdZ, ((0, 0), (0, 0), (K - 1, K - 1)))
        W_flip = self.W[:, :, ::-1]
        dLdA = np.zeros(self.A.shape, dtype=self.A.dtype)
        for i in range(W_in):
            dLdA[:, :, i] = np.tensordot(dLdZ_pad[:, :, i:i + K], W_flip, axes=([1, 2], [0, 2]))
        return dLdA


class Conv1d:
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding=0,
                 weight_init_fn=None, bias_init_fn=None):
        self.stride = stride
        self.pad = padding
        self.conv1d_stride1 = Conv1d_stride1(
            in_channels, out_channels, kernel_size, weight_init_fn, bias_init_fn)
        self.downsample1d = Downsample1d(stride)

    def forward(self, A):
        A_pad = np.pad(A, ((0, 0), (0, 0), (self.pad, self.pad)))
        return self.downsample1d.forward(self.conv1d_stride1.forward(A_pad))

    def backward(self, dLdZ):
        dLdA_pad = self.conv1d_stride1.backward(self.downsample1d.backward(dLdZ))
        W_pad = dLdA_pad.shape[2]
        return dLdA_pad[:, :, self.pad:W_pad - self.pad]


class Conv2d_stride1:
    """Input ``(N, C_in, H, W)``, kernel ``(C_out, C_in, K, K)``."""

    def __init__(self, in_channels, out_channels, kernel_size,
                 weight_init_fn=None, bias_init_fn=None):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size

        shape = (out_channels, in_channels, kernel_size, kernel_size)
        self.W = np.random.normal(0, 1.0, shape) if weight_init_fn is None else weight_init_fn(*shape)
        self.b = np.zeros(out_channels) if bias_init_fn is None else bias_init_fn(out_channels)
        self.dLdW = np.zeros(self.W.shape)
        self.dLdb = np.zeros(self.b.shape)

    def forward(self, A):
        self.A = A
        K = self.kernel_size
        N, _, H_in, W_in = A.shape
        H_out, W_out = H_in - K + 1, W_in - K + 1

        Z = np.zeros((N, self.out_channels, H_out, W_out), dtype=A.dtype)
        for i in range(H_out):
            for j in range(W_out):
                patch = A[:, :, i:i + K, j:j + K]
                Z[:, :, i, j] = np.tensordot(patch, self.W, axes=([1, 2, 3], [1, 2, 3]))
        return Z + self.b.reshape(1, -1, 1, 1)

    def backward(self, dLdZ):
        K = self.kernel_size
        H_in, W_in = self.A.shape[2:]
        H_out, W_out = dLdZ.shape[2:]

        self.dLdb = np.sum(dLdZ, axis=(0, 2, 3))
        self.dLdW = np.zeros(self.W.shape, dtype=self.W.dtype)
        for p in range(K):
            for q in range(K):
                region = self.A[:, :, p:p + H_out, q:q + W_out]
                self.dLdW[:, :, p, q] = np.tensordot(dLdZ, region, axes=([0, 2, 3], [0, 2, 3]))

        dLdZ_pad = np.pad(dLdZ, ((0, 0), (0, 0), (K - 1, K - 1), (K - 1, K - 1)))
        W_flip = self.W[:, :, ::-1, ::-1]
        dLdA = np.zeros(self.A.shape, dtype=self.A.dtype)
        for i in range(H_in):
            for j in range(W_in):
                patch = dLdZ_pad[:, :, i:i + K, j:j + K]
                dLdA[:, :, i, j] = np.tensordot(patch, W_flip, axes=([1, 2, 3], [0, 2, 3]))
        return dLdA


class Conv2d:
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding=0,
                 weight_init_fn=None, bias_init_fn=None):
        self.stride = stride
        self.pad = padding
        self.conv2d_stride1 = Conv2d_stride1(
            in_channels, out_channels, kernel_size, weight_init_fn, bias_init_fn)
        self.downsample2d = Downsample2d(stride)

    def forward(self, A):
        A_pad = np.pad(A, ((0, 0), (0, 0), (self.pad, self.pad), (self.pad, self.pad)))
        return self.downsample2d.forward(self.conv2d_stride1.forward(A_pad))

    def backward(self, dLdZ):
        dLdA_pad = self.conv2d_stride1.backward(self.downsample2d.backward(dLdZ))
        H_pad, W_pad = dLdA_pad.shape[2:]
        return dLdA_pad[:, :, self.pad:H_pad - self.pad, self.pad:W_pad - self.pad]


class ConvTranspose1d:
    """
    Matches ``torch.nn.ConvTranspose1d`` with ``padding = kernel_size - 1`` and a
    kernel that is flipped and has its channel axes swapped.
    """

    def __init__(self, in_channels, out_channels, kernel_size, upsampling_factor,
                 weight_init_fn=None, bias_init_fn=None):
        self.upsampling_factor = upsampling_factor
        self.upsample1d = Upsample1d(upsampling_factor)
        self.conv1d_stride1 = Conv1d_stride1(
            in_channels, out_channels, kernel_size, weight_init_fn, bias_init_fn)

    def forward(self, A):
        return self.conv1d_stride1.forward(self.upsample1d.forward(A))

    def backward(self, dLdZ):
        return self.upsample1d.backward(self.conv1d_stride1.backward(dLdZ))


class ConvTranspose2d:
    """The 2-d counterpart of ``ConvTranspose1d``, with the same kernel convention."""

    def __init__(self, in_channels, out_channels, kernel_size, upsampling_factor,
                 weight_init_fn=None, bias_init_fn=None):
        self.upsampling_factor = upsampling_factor
        self.upsample2d = Upsample2d(upsampling_factor)
        self.conv2d_stride1 = Conv2d_stride1(
            in_channels, out_channels, kernel_size, weight_init_fn, bias_init_fn)

    def forward(self, A):
        return self.conv2d_stride1.forward(self.upsample2d.forward(A))

    def backward(self, dLdZ):
        return self.upsample2d.backward(self.conv2d_stride1.backward(dLdZ))
