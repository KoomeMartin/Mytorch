"""Layers that record themselves on an ``Autograd`` tape instead of defining ``backward``."""

from .activation import Identity, ReLU, Sigmoid, Tanh
from .conv import Conv1d, Conv1d_stride1, Conv2d, Conv2d_stride1
from .linear import Linear
from .loss import MSELoss, SoftmaxCrossEntropy
from .reshape import Downsample1d, Downsample2d, Flatten
