"""
An MLP that scans a sequence is a convolutional network.

Both models slide the same MLP (192-8-16-4, looking at 8 frames of 24 features)
over a sequence with a stride of 4. The simple version reads the whole window in
its first layer. The distributed version splits the window over three layers, which
is possible when the MLP's weights are shared between parts of the window.
"""

from mytorch.nn import Conv1d, Flatten, ReLU


class _ScanningMLP:
    def forward(self, A):
        """``(N, 24, T)`` to the flattened outputs of every window."""
        for layer in self.layers:
            A = layer.forward(A)
        return A

    def backward(self, dLdZ):
        for layer in reversed(self.layers):
            dLdZ = layer.backward(dLdZ)
        return dLdZ

    def _build(self, conv1, conv2, conv3):
        self.conv1, self.conv2, self.conv3 = conv1, conv2, conv3
        self.layers = [conv1, ReLU(), conv2, ReLU(), conv3, Flatten()]


class CNN_SimpleScanningMLP(_ScanningMLP):
    def __init__(self):
        self._build(
            Conv1d(in_channels=24, out_channels=8, kernel_size=8, stride=4),
            Conv1d(in_channels=8, out_channels=16, kernel_size=1, stride=1),
            Conv1d(in_channels=16, out_channels=4, kernel_size=1, stride=1),
        )

    def init_weights(self, weights):
        """Load MLP weights, each of shape ``(in_features, out_features)``."""
        w1, w2, w3 = weights
        # Each column of w1 is a flattened (frames, features) window.
        self.conv1.conv1d_stride1.W = w1.T.reshape(8, 8, 24).transpose(0, 2, 1)
        self.conv2.conv1d_stride1.W = w2.T.reshape(16, 1, 8).transpose(0, 2, 1)
        self.conv3.conv1d_stride1.W = w3.T.reshape(4, 1, 16).transpose(0, 2, 1)


class CNN_DistributedScanningMLP(_ScanningMLP):
    def __init__(self):
        self._build(
            Conv1d(in_channels=24, out_channels=2, kernel_size=2, stride=2),
            Conv1d(in_channels=2, out_channels=8, kernel_size=2, stride=2),
            Conv1d(in_channels=8, out_channels=4, kernel_size=2, stride=1),
        )

    def init_weights(self, weights):
        """Load the first copy of each group of shared MLP weights."""
        w1, w2, w3 = weights
        self.conv1.conv1d_stride1.W = w1[:48, :2].T.reshape(2, 2, 24).transpose(0, 2, 1)
        self.conv2.conv1d_stride1.W = w2[:4, :8].T.reshape(8, 2, 2).transpose(0, 2, 1)
        self.conv3.conv1d_stride1.W = w3[:16, :4].T.reshape(4, 2, 8).transpose(0, 2, 1)
