from mytorch.nn import Conv1d, Flatten, Linear


class CNN:
    """
    1-d convolutions with activations, then flatten and one linear layer.

    :param input_width: width of the input to the first convolution
    :param num_input_channels: channels of that input
    :param num_channels: output channels of each convolution
    :param kernel_sizes: kernel width of each convolution
    :param strides: stride of each convolution
    :param num_linear_neurons: output size of the linear layer
    :param activations: one activation object per convolution
    :param conv_weight_init_fn: called with ``(out_channels, in_channels, kernel_size)``
    :param bias_init_fn: called with ``out_channels`` for each convolution
    :param linear_weight_init_fn: called with ``(out_features, in_features)``
    :param criterion: loss with ``forward(logits, labels)`` and ``backward()``
    :param lr: learning rate used by ``step``
    """

    def __init__(self, input_width, num_input_channels, num_channels, kernel_sizes, strides,
                 num_linear_neurons, activations, conv_weight_init_fn, bias_init_fn,
                 linear_weight_init_fn, criterion, lr):
        self.activations = activations
        self.criterion = criterion
        self.lr = lr

        self.convolutional_layers = []
        in_channels, width = num_input_channels, input_width
        for out_channels, kernel_size, stride in zip(num_channels, kernel_sizes, strides):
            self.convolutional_layers.append(Conv1d(
                in_channels, out_channels, kernel_size, stride,
                weight_init_fn=conv_weight_init_fn, bias_init_fn=bias_init_fn))
            width = (width - kernel_size) // stride + 1
            in_channels = out_channels

        self.flatten = Flatten()
        self.linear_layer = Linear(in_channels * width, num_linear_neurons)
        self.linear_layer.W = linear_weight_init_fn(*self.linear_layer.W.shape)

    def forward(self, A):
        """``(N, num_input_channels, input_width)`` to ``(N, num_linear_neurons)``."""
        for conv, activation in zip(self.convolutional_layers, self.activations):
            A = activation.forward(conv.forward(A))
        self.Z = self.linear_layer.forward(self.flatten.forward(A))
        return self.Z

    def backward(self, labels):
        """Compute the loss against ``labels`` and return the gradient for the input."""
        self.loss = self.criterion.forward(self.Z, labels)
        grad = self.linear_layer.backward(self.criterion.backward())
        grad = self.flatten.backward(grad)
        for conv, activation in zip(reversed(self.convolutional_layers),
                                    reversed(self.activations)):
            grad = conv.backward(activation.backward(grad))
        return grad

    def step(self):
        """Plain gradient descent. ``mytorch.optim`` works on this model as well."""
        for layer in [c.conv1d_stride1 for c in self.convolutional_layers] + [self.linear_layer]:
            layer.W = layer.W - self.lr * layer.dLdW
            layer.b = layer.b - self.lr * layer.dLdb
