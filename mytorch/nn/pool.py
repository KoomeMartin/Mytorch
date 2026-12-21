"""Pooling over ``(N, C, H, W)`` inputs, built as stride-1 pooling plus downsampling."""

import numpy as np

from .resampling import Downsample2d


class MaxPool2d_stride1:
    def __init__(self, kernel):
        self.kernel = kernel

    def forward(self, A):
        self.A_shape = A.shape
        N, C, H_in, W_in = A.shape
        K = self.kernel
        H_out, W_out = H_in - K + 1, W_in - K + 1

        Z = np.zeros((N, C, H_out, W_out), dtype=A.dtype)
        # Offset of the winner inside each window, so backward knows where to route.
        self.max_p = np.zeros((N, C, H_out, W_out), dtype=int)
        self.max_q = np.zeros((N, C, H_out, W_out), dtype=int)

        for i in range(H_out):
            for j in range(W_out):
                flat = A[:, :, i:i + K, j:j + K].reshape(N, C, K * K)
                p, q = np.unravel_index(np.argmax(flat, axis=2), (K, K))
                self.max_p[:, :, i, j] = p
                self.max_q[:, :, i, j] = q
                Z[:, :, i, j] = np.max(flat, axis=2)
        return Z

    def backward(self, dLdZ):
        N, C, H_out, W_out = dLdZ.shape
        dLdA = np.zeros(self.A_shape, dtype=dLdZ.dtype)
        n_idx, c_idx = np.meshgrid(np.arange(N), np.arange(C), indexing="ij")

        for i in range(H_out):
            for j in range(W_out):
                rows = i + self.max_p[:, :, i, j]
                cols = j + self.max_q[:, :, i, j]
                dLdA[n_idx, c_idx, rows, cols] += dLdZ[:, :, i, j]
        return dLdA


class MeanPool2d_stride1:
    def __init__(self, kernel):
        self.kernel = kernel

    def forward(self, A):
        self.A_shape = A.shape
        N, C, H_in, W_in = A.shape
        K = self.kernel
        H_out, W_out = H_in - K + 1, W_in - K + 1

        Z = np.zeros((N, C, H_out, W_out), dtype=A.dtype)
        for i in range(H_out):
            for j in range(W_out):
                Z[:, :, i, j] = np.mean(A[:, :, i:i + K, j:j + K], axis=(2, 3))
        return Z

    def backward(self, dLdZ):
        K = self.kernel
        _, _, H_out, W_out = dLdZ.shape
        dLdA = np.zeros(self.A_shape, dtype=dLdZ.dtype)

        for i in range(H_out):
            for j in range(W_out):
                share = dLdZ[:, :, i, j] / (K * K)
                dLdA[:, :, i:i + K, j:j + K] += share[:, :, None, None]
        return dLdA


class MaxPool2d:
    def __init__(self, kernel, stride):
        self.kernel = kernel
        self.stride = stride
        self.maxpool2d_stride1 = MaxPool2d_stride1(kernel)
        self.downsample2d = Downsample2d(stride)

    def forward(self, A):
        return self.downsample2d.forward(self.maxpool2d_stride1.forward(A))

    def backward(self, dLdZ):
        return self.maxpool2d_stride1.backward(self.downsample2d.backward(dLdZ))


class MeanPool2d:
    def __init__(self, kernel, stride):
        self.kernel = kernel
        self.stride = stride
        self.meanpool2d_stride1 = MeanPool2d_stride1(kernel)
        self.downsample2d = Downsample2d(stride)

    def forward(self, A):
        return self.downsample2d.forward(self.meanpool2d_stride1.forward(A))

    def backward(self, dLdZ):
        return self.meanpool2d_stride1.backward(self.downsample2d.backward(dLdZ))
