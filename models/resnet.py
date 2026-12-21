from mytorch.nn import BatchNorm2d, Conv2d, Identity, ReLU


class ConvBN:
    """A 2-d convolution followed by batch normalisation."""

    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        self.layers = [
            Conv2d(in_channels, out_channels, kernel_size, stride, padding),
            BatchNorm2d(out_channels),
        ]

    def forward(self, A):
        for layer in self.layers:
            A = layer.forward(A)
        return A

    def backward(self, grad):
        for layer in reversed(self.layers):
            grad = layer.backward(grad)
        return grad


class ResBlock:
    """
    ``ReLU(F(A) + shortcut(A))`` with F = ConvBN, ReLU, 1x1 ConvBN.

    The shortcut is the identity when F keeps the shape of its input and a ConvBN
    otherwise.
    """

    def __init__(self, in_channels, out_channels, filter_size, stride=3, padding=1):
        self.conv_block = [
            ConvBN(in_channels, out_channels, filter_size, stride, padding),
            ReLU(),
            ConvBN(out_channels, out_channels, 1, 1, 0),
        ]
        self.final_activation = ReLU()
        if stride == 1 and in_channels == out_channels and filter_size == 1 and padding == 0:
            self.residual_connection = Identity()
        else:
            self.residual_connection = ConvBN(
                in_channels, out_channels, filter_size, stride, padding)

    def forward(self, A):
        Z = A
        for layer in self.conv_block:
            Z = layer.forward(Z)
        return self.final_activation.forward(Z + self.residual_connection.forward(A))

    def backward(self, grad):
        # The addition copies the gradient to both branches; their results add up.
        grad = self.final_activation.backward(grad)
        shortcut_grad = self.residual_connection.backward(grad)
        for layer in reversed(self.conv_block):
            grad = layer.backward(grad)
        return grad + shortcut_grad
