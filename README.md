# MyTorch

**A deep-learning library written from scratch in NumPy, and checked against PyTorch.**

MyTorch rebuilds the core of PyTorch to show how it works: layers, losses, optimizers and an
automatic differentiation engine. It covers MLPs, convolutional and residual networks, recurrent
networks with CTC, and the attention used in transformers. The library itself uses only NumPy,
plus SciPy for one function (`erf`, in GELU).

I built it in pieces over the homeworks of **CMU 11-785, Introduction to Deep Learning
(Fall 2026)**. This repository brings those pieces together into one package.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/library-map-dark.svg">
  <img alt="Map of the library. mytorch.nn holds core, regularisation, convolution, sequence and attention layers with hand-derived backward passes. mytorch.autograd holds the tape, gradient buffer, primitives, layers and gradcheck. Both feed the optimizers in mytorch.optim." src="assets/library-map-light.svg" width="100%">
</picture>

## Two ways to compute a gradient

The library has two APIs, which follow the order in which I learned the material.

**`mytorch.nn`: derive it by hand.** Each layer has a hand-written `forward` and `backward`, based on
the chain rule. Training calls the `backward` methods in reverse order.

```python
import numpy as np
from mytorch import nn
from mytorch.optim import Adam

layers = [nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 3)]
for layer in layers[::2]:
    layer.init_weights(np.random.normal(0, 0.1, layer.W.shape), layer.b)

criterion = nn.CrossEntropyLoss()
optimizer = Adam(layers, lr=0.01)

x, y = np.random.normal(size=(8, 2)), np.eye(3)[np.random.randint(0, 3, 8)]

out = x
for layer in layers:
    out = layer.forward(out)
loss = criterion.forward(out, y)

grad = criterion.backward()
for layer in reversed(layers):
    grad = layer.backward(grad)
optimizer.step()
```

**`mytorch.autograd`: let the engine derive it.** Layers only define `forward`. Each operation is
recorded on a tape, which is then replayed in reverse.

```python
from mytorch.autograd import Autograd, nn as ann

engine = Autograd()
model = [ann.Linear(2, 16, engine), ann.ReLU(engine), ann.Linear(16, 3, engine)]
criterion = ann.SoftmaxCrossEntropy(engine)
optimizer = Adam(model, lr=0.01)

out = x
for layer in model:
    out = layer(out)
loss = criterion(y, out)      # the target comes first in this API
criterion.backward()          # fills dW and db on every layer
optimizer.step()
engine.zero_grad()
optimizer.zero_grad()
```

[`examples/train_spiral.py`](examples/train_spiral.py) trains the same network both ways, from the
same starting weights. The two runs agree to floating-point precision:

```text
layers    first loss 1.1216   last loss 0.0028   test accuracy 99.7%
autograd  first loss 1.1216   last loss 0.0028   test accuracy 99.7%
largest loss difference over 300 steps: 1.1e-16
```

## What is implemented

| Area | MyTorch | PyTorch counterpart | First built in |
|---|---|---|---|
| Linear layer | `Linear` | `nn.Linear` | HW1 |
| Activations | `Identity`, `Sigmoid`, `Tanh`, `ReLU`, `GELU`, `Swish` (learnable β), `Softmax` | `nn.ReLU`, `nn.GELU`, … | HW1, HW3 |
| Losses | `MSELoss`, `CrossEntropyLoss` | same names | HW1 |
| Optimizers | `SGD` with momentum, `Adam`, `AdamW` | `torch.optim` | HW1, HW1 bonus |
| Normalisation | `BatchNorm1d`, `BatchNorm2d`, `LayerNorm1d`, `LayerNorm2d` | `nn.BatchNorm1d`, `nn.LayerNorm`, … | HW1, bonuses |
| Dropout | `Dropout`, `Dropout2d` | same names | bonuses |
| Autograd | `Autograd`, `functional`, `gradcheck`, taped layers | `torch.autograd` | HW1 autograd, later extended to convolutions |
| Convolution | `Conv1d`, `Conv2d`, `ConvTranspose1d`, `ConvTranspose2d` | same names | HW2 |
| Pooling, resampling | `MaxPool2d`, `MeanPool2d`, `Upsample*`, `Downsample*` | `nn.MaxPool2d`, `nn.AvgPool2d`, … | HW2, bonuses |
| Recurrent | `RNNCell`, `GRUCell` | same names | HW3 |
| CTC | `CTCLoss`, `GreedySearchDecoder`, `BeamSearchDecoder` | `nn.CTCLoss` | HW3 |
| Attention | `ScaledDotProductAttention`, `MultiHeadAttention` | `F.scaled_dot_product_attention`, `nn.MultiheadAttention` | HW3 |
| Shared-head attention | `GroupedQueryAttention`, `MultiQueryAttention` | no dedicated module | HW4 |

[`models/`](models) assembles these into complete networks: MLPs, a 1-d CNN, a residual block, a
stacked RNN classifier trained with backpropagation through time, a GRU character predictor, and
two "scanning MLPs" that show an MLP sliding over a sequence is a convolution.

## Ideas worth a closer look

- **Strided and transposed convolutions are compositions.** Only the stride-1 layers contain
  convolution arithmetic. Striding adds downsampling after them, and transposing adds zero
  insertion before them. The backward passes compose in the same way.
  ([`conv.py`](mytorch/nn/conv.py))
- **Gradients accumulate.** In a skip connection, one array feeds two operations, so its gradient
  is a sum. The engine keeps one slot per array and adds each contribution to it.
  ([`gradient_buffer.py`](mytorch/autograd/gradient_buffer.py))
- **Softmax does not need its Jacobian.** The product `(diag(a) - a aᵀ) g` simplifies to
  `a * (g - a·g)`, which replaces a `C x C` matrix per sample with one line.
  ([`activation.py`](mytorch/nn/activation.py))
- **Multi-head and multi-query attention are one algorithm.** Both are grouped-query attention, with
  as many key/value heads as query heads or with just one. Sharing a head repeats it in the forward
  pass, so its gradient is a sum over the copies. ([`attention.py`](mytorch/nn/attention.py))
- **CTC sums over every alignment.** The forward-backward algorithm does this without listing them,
  and beam search has to track paths that end in a blank separately. ([`ctc.py`](mytorch/nn/ctc.py),
  [`decoding.py`](mytorch/decoding.py))

## Testing

138 tests compare MyTorch with PyTorch in float64, covering outputs, input gradients and
parameter gradients. PyTorch is needed only for the tests. Three kinds of check do not rely on it:

- `gradcheck` compares the autograd primitives and the CTC gradient with finite differences.
- Beam search with a full beam is compared with a brute-force sum over every path.
- The scanning MLPs are compared with a plain loop that slides the MLP along the input.

```bash
pip install -e ".[test]"
```

```bash
pytest
```

## Getting started

Requires Python 3.9 or later. From the repository root:

```bash
pip install -e .
```

```bash
python -m examples.train_spiral
```

## Repository structure

```text
mytorch/
├── nn/              layers and losses with hand-derived backward passes
├── autograd/        tape, gradient buffer, primitives, gradcheck
│   └── nn/          layers that record themselves on the tape
├── optim/           SGD, Adam, AdamW
└── decoding.py      greedy and beam search for CTC
models/              reference models built from the layers
examples/            one network trained with both APIs
tests/               comparisons with PyTorch
scripts/             generates the figure above
```

## Changes from the homework versions

Each homework had its own copy of the shared files, so I merged them into a single version of each
class. Consolidating and testing them together also exposed bugs, which are fixed here:

| Component | Problem | Fix |
|---|---|---|
| `CTCLoss` | A `1e-12` added to a denominator swamped the true value on longer inputs. In a 40-frame check, the gradient had almost vanished. | Divide by the exact total |
| `CTCLoss` | A second call reused the first batch's posteriors, and a custom blank index was ignored. | Reset the state on every call, and pass the index on |
| `RNNPhonemeClassifier` | Hidden states from earlier batches leaked into backpropagation, and the caller's `h_0` was overwritten. | Reset the states, and copy `h_0` |
| `Dropout` | `backward` left out the `1 / (1 - p)` scale used in `forward`. | Apply the same scale |
| `CrossEntropyLoss` | The loss was infinite for extreme logits and wrong for soft targets. | Compute it from the log-softmax |
| Autograd `Identity` | Returned its input array, which doubled the gradient in the middle of a network. | Return a copy |

The optimizers now find every parameter in a model, including those of convolution, normalisation
and recurrent layers. The originals handled linear layers only.

## Limitations

MyTorch is for learning, not for production use.

- It runs on the CPU, and convolutions loop over positions in Python, so they are slow.
- `Linear` starts with zero weights in `mytorch.nn`. Call `init_weights` before training.
- `GRUCell` takes one unbatched time step, and the decoders take one sequence at a time.
- `RNNCell` averages its gradients over the batch, while `Linear` sums them.
- `CTCLoss` works with probabilities rather than log-probabilities. Inputs of several hundred frames
  can underflow. Its loss value is the expected divergence, not PyTorch's `-log P(target)`, but its
  gradient is that of `-log P(target)`, summed over the batch.

## Acknowledgements

The course staff of 11-785 at Carnegie Mellon University designed the assignments and the MyTorch
structure, and provided the starter code, including the original gradient buffer. The course's
handouts, autograders and reference outputs are not included here.

If you are taking 11-785 or a similar course, please follow its academic-integrity policy and write
your own solutions.

**Author:** Martin Koome
