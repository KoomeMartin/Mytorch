"""
Resampling layers.

``Downsample`` and ``Upsample`` (zero insertion) are the pieces that turn a
stride-1 convolution into a strided or transposed one. ``UpsampleNearest``
repeats values instead of inserting zeros.
"""

import numpy as np


class Downsample1d:
    """Keep every k-th position of an ``(N, C, W)`` input."""

    def __init__(self, downsampling_factor):
        self.downsampling_factor = downsampling_factor

    def forward(self, A):
        self.W_in = A.shape[2]
        return A[:, :, :: self.downsampling_factor]

    def backward(self, dLdZ):
        # Several input widths give the same output width, so W_in is remembered.
        N, C, _ = dLdZ.shape
        dLdA = np.zeros((N, C, self.W_in), dtype=dLdZ.dtype)
        dLdA[:, :, :: self.downsampling_factor] = dLdZ
        return dLdA


class Downsample2d:
    """Keep every k-th row and column of an ``(N, C, H, W)`` input."""

    def __init__(self, downsampling_factor):
        self.downsampling_factor = downsampling_factor

    def forward(self, A):
        k = self.downsampling_factor
        self.H_in, self.W_in = A.shape[2:]
        return A[:, :, ::k, ::k]

    def backward(self, dLdZ):
        k = self.downsampling_factor
        N, C, _, _ = dLdZ.shape
        dLdA = np.zeros((N, C, self.H_in, self.W_in), dtype=dLdZ.dtype)
        dLdA[:, :, ::k, ::k] = dLdZ
        return dLdA


class Upsample1d:
    """Insert ``k - 1`` zeros between neighbours: W becomes ``k (W - 1) + 1``."""

    def __init__(self, upsampling_factor):
        self.upsampling_factor = upsampling_factor

    def forward(self, A):
        k = self.upsampling_factor
        N, C, W_in = A.shape
        Z = np.zeros((N, C, k * (W_in - 1) + 1), dtype=A.dtype)
        Z[:, :, ::k] = A
        return Z

    def backward(self, dLdZ):
        return dLdZ[:, :, :: self.upsampling_factor]


class Upsample2d:
    """Insert ``k - 1`` zeros between neighbours along both height and width."""

    def __init__(self, upsampling_factor):
        self.upsampling_factor = upsampling_factor

    def forward(self, A):
        k = self.upsampling_factor
        N, C, H_in, W_in = A.shape
        Z = np.zeros((N, C, k * (H_in - 1) + 1, k * (W_in - 1) + 1), dtype=A.dtype)
        Z[:, :, ::k, ::k] = A
        return Z

    def backward(self, dLdZ):
        k = self.upsampling_factor
        return dLdZ[:, :, ::k, ::k]


class UpsampleNearest1d:
    """Repeat each value k times: W becomes ``k W``."""

    def __init__(self, upsampling_factor):
        self.upsampling_factor = upsampling_factor

    def forward(self, A):
        self.A_shape = A.shape
        return np.repeat(A, self.upsampling_factor, axis=2)

    def backward(self, dLdZ):
        N, C, W = self.A_shape
        return dLdZ.reshape(N, C, W, self.upsampling_factor).sum(axis=3)


class UpsampleNearest2d:
    """Repeat each pixel into a ``k x k`` block."""

    def __init__(self, upsampling_factor):
        self.upsampling_factor = upsampling_factor

    def forward(self, A):
        k = self.upsampling_factor
        self.A_shape = A.shape
        return np.repeat(np.repeat(A, k, axis=2), k, axis=3)

    def backward(self, dLdZ):
        k = self.upsampling_factor
        N, C, H, W = self.A_shape
        return dLdZ.reshape(N, C, H, k, W, k).sum(axis=(3, 5))
