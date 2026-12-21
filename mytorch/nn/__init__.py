"""Layers with hand-derived ``forward`` and ``backward`` passes."""

from .activation import GELU, Identity, ReLU, Sigmoid, Softmax, Swish, Tanh
from .attention import (
    GroupedQueryAttention,
    MultiHeadAttention,
    MultiQueryAttention,
    ScaledDotProductAttention,
)
from .conv import (
    Conv1d,
    Conv1d_stride1,
    Conv2d,
    Conv2d_stride1,
    ConvTranspose1d,
    ConvTranspose2d,
)
from .ctc import CTC, CTCLoss
from .dropout import Dropout, Dropout2d
from .flatten import Flatten
from .linear import Linear
from .loss import CrossEntropyLoss, MSELoss
from .normalization import BatchNorm1d, BatchNorm2d, LayerNorm1d, LayerNorm2d
from .pool import (
    MaxPool2d,
    MaxPool2d_stride1,
    MeanPool2d,
    MeanPool2d_stride1,
)
from .recurrent import GRUCell, RNNCell
from .resampling import (
    Downsample1d,
    Downsample2d,
    Upsample1d,
    Upsample2d,
    UpsampleNearest1d,
    UpsampleNearest2d,
)
