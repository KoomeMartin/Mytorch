# MyTorch

**A deep-learning library built from scratch in NumPy, modelled on PyTorch.**

Frameworks like PyTorch hide most of deep learning behind a single call to `loss.backward()`.
MyTorch opens that box. It implements the layers, loss functions, optimizers and automatic
differentiation engine that modern neural networks rely on, using array operations and the chain
rule. Its outputs and gradients are tested against PyTorch.

The library covers the main families of neural networks: multilayer perceptrons, convolutional and
residual networks, recurrent networks with CTC for speech, and the attention layers behind
transformers. It was built as part of **11-785, Introduction to Deep Learning, at Carnegie Mellon
University**.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/library-map-dark.svg">
  <img alt="Map of the library. mytorch.nn holds core, regularisation, convolution, sequence and attention layers with hand-derived backward passes. mytorch.autograd holds the tape, gradient buffer, primitives, layers and gradcheck. Both feed the optimizers in mytorch.optim." src="assets/library-map-light.svg" width="100%">
</picture>

## Why build it from scratch

Training any neural network comes down to four steps:

1. **Forward:** compute a prediction, layer by layer.
2. **Loss:** measure how wrong it is.
3. **Backward:** work out how much each parameter contributed to the error.
4. **Update:** move each parameter in the direction that reduces the error.

The third step is the hard one, and it is the one frameworks automate. MyTorch implements it in two
ways: with gradients derived by hand for every layer, and with an engine that derives them
automatically.

## Two ways to compute a gradient

### By hand: `mytorch.nn`

Each layer has a `forward` that computes its output and a `backward` that applies the chain rule to
it. Training calls the `backward` methods in reverse order.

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

### Automatically: `mytorch.autograd`

Here a layer only defines `forward`. The engine records every operation on a tape, then replays the
tape in reverse to compute all the gradients. This is the idea behind PyTorch's autograd.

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

### Both give the same answer

[`examples/train_spiral.py`](examples/train_spiral.py) trains the same classifier with each API,
from the same starting weights, to separate three interleaved spirals. The two runs agree to
floating-point precision:

```text
layers    first loss 1.1216   last loss 0.0028   test accuracy 99.7%
autograd  first loss 1.1216   last loss 0.0028   test accuracy 99.7%
largest loss difference over 300 steps: 1.1e-16
```

## What is implemented

| Area | MyTorch | PyTorch counterpart |
|---|---|---|
| Linear layer | `Linear` | `nn.Linear` |
| Activations | `Identity`, `Sigmoid`, `Tanh`, `ReLU`, `GELU`, `Swish` (learnable β), `Softmax` | `nn.ReLU`, `nn.GELU`, … |
| Losses | `MSELoss`, `CrossEntropyLoss`, `CTCLoss` | same names |
| Optimizers | `SGD` with momentum, `Adam`, `AdamW` | `torch.optim` |
| Normalisation | `BatchNorm1d`, `BatchNorm2d`, `LayerNorm1d`, `LayerNorm2d` | `nn.BatchNorm1d`, `nn.LayerNorm`, … |
| Dropout | `Dropout`, `Dropout2d` | same names |
| Convolution | `Conv1d`, `Conv2d`, `ConvTranspose1d`, `ConvTranspose2d` | same names |
| Pooling, resampling | `MaxPool2d`, `MeanPool2d`, `Upsample*`, `Downsample*` | `nn.MaxPool2d`, `nn.AvgPool2d`, … |
| Recurrent | `RNNCell`, `GRUCell` | same names |
| Attention | `ScaledDotProductAttention`, `MultiHeadAttention`, `GroupedQueryAttention`, `MultiQueryAttention` | `F.scaled_dot_product_attention`, `nn.MultiheadAttention` |
| Sequence decoding | `GreedySearchDecoder`, `BeamSearchDecoder` | none in core PyTorch |
| Autograd | `Autograd`, `functional`, `gradcheck` | `torch.autograd` |

[`models/`](models) combines these into networks:

- multilayer perceptrons
- a 1-d convolutional network
- a residual block, as used in ResNet
- a stacked RNN classifier, trained with backpropagation through time
- a GRU character predictor
- two "scanning" MLPs, which show that sliding an MLP along a sequence is a convolution

## How the main pieces work

**Automatic differentiation.** The engine stores each operation with its inputs, its output and a
function that computes its gradient. Going backward, it passes the gradient from each output to the
inputs. An array used in several places, as in a skip connection, receives the sum of the gradients
from all of them. ([`engine.py`](mytorch/autograd/engine.py),
[`gradient_buffer.py`](mytorch/autograd/gradient_buffer.py))

**Convolution.** A kernel slides over the input and takes a weighted sum at each position. Strided
convolution is a plain convolution followed by downsampling, and transposed convolution is
upsampling followed by a plain convolution. The gradients compose in the same way.
([`conv.py`](mytorch/nn/conv.py))

**Recurrence.** An RNN reuses one set of weights at every time step, so its gradient flows back
through the whole sequence. The GRU adds gates that control how much of the past to keep.
([`recurrent.py`](mytorch/nn/recurrent.py))

**CTC.** In speech recognition, the transcript does not say which audio frame each symbol belongs
to. CTC solves this by summing over every possible alignment, using dynamic programming. Greedy and
beam search then turn the network's per-frame output into text. ([`ctc.py`](mytorch/nn/ctc.py),
[`decoding.py`](mytorch/decoding.py))

**Attention.** Each query is compared with every key, and the resulting weights mix the values.
Multi-head attention does this several times in parallel. Grouped-query and multi-query attention
share keys and values between heads, which saves parameters and memory.
([`attention.py`](mytorch/nn/attention.py))

**Optimizers.** SGD follows the gradient, optionally with momentum. Adam adapts the step size of
each parameter, and AdamW adds decoupled weight decay. All three work with both APIs.
([`optim/`](mytorch/optim))

## Getting started

Requires Python 3.9 or later. MyTorch depends only on NumPy, and on SciPy for the error function in
GELU.

```bash
git clone https://github.com/KoomeMartin/Mytorch.git
```

```bash
cd Mytorch
```

```bash
pip install -e .
```

```bash
python -m examples.train_spiral
```

## Testing

138 tests check the library, most of them by comparing outputs and gradients with PyTorch in
float64. Others use finite differences or brute-force calculations, which do not depend on PyTorch.

```bash
pip install -e ".[test]"
```

```bash
pytest
```

## Repository structure

```text
mytorch/
├── nn/              layers and losses with hand-derived gradients
├── autograd/        automatic differentiation engine
│   └── nn/          layers that use the engine
├── optim/           SGD, Adam, AdamW
└── decoding.py      greedy and beam search for CTC
models/              networks built from the layers
examples/            one classifier trained with both APIs
tests/               comparisons with PyTorch
scripts/             generates the figure above
```

## Usage notes

MyTorch is written to be read and learned from, so it favours clarity over speed and runs on the CPU.

- `mytorch.nn.Linear` starts with zero weights. Call `init_weights` before training.
- `GRUCell` processes one unbatched time step, and the decoders process one sequence at a time.
- `RNNCell` averages its gradients over the batch, while `Linear` sums them.
- `CTCLoss` takes probabilities rather than log-probabilities, and suits inputs of up to a few
  hundred frames. It reports the expected divergence, so its value differs from PyTorch's, which is
  `-log P(target)`.

## Acknowledgements

MyTorch was developed in 11-785, Introduction to Deep Learning, at Carnegie Mellon University. The
course staff designed the assignments and the library's structure, and provided the starter code.

**Author:** Martin Koome Karimi
