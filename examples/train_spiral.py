"""
Train the same classifier twice, once with each of MyTorch's two APIs.

The network, initial weights, batches and optimizer are identical, so the two runs
should agree up to floating-point error. Run from the repository root:

    python -m examples.train_spiral
"""

import numpy as np

from mytorch import autograd, nn
from mytorch.optim import Adam

SIZES = [2, 64, 64, 3]
STEPS = 300


def make_spirals(rng, points_per_class=200, classes=3):
    """Interleaved spirals: easy to see, impossible to separate with straight lines."""
    X, labels = [], []
    for c in range(classes):
        radius = np.linspace(0.05, 1, points_per_class)
        angle = 4 * radius + 2 * np.pi * c / classes + rng.normal(0, 0.25, points_per_class)
        X.append(np.column_stack([radius * np.cos(angle), radius * np.sin(angle)]))
        labels.append(np.full(points_per_class, c))
    return np.concatenate(X), np.concatenate(labels)


def initial_weights(rng):
    return [(rng.normal(0, np.sqrt(2 / n_in), (n_out, n_in)), np.zeros(n_out))
            for n_in, n_out in zip(SIZES[:-1], SIZES[1:])]


def batches(X, Y, seed=0):
    rng = np.random.default_rng(seed)
    for _ in range(STEPS):
        index = rng.choice(len(X), 64, replace=False)
        yield X[index], Y[index]


def train_with_layers(X, Y, weights):
    """Every layer has a hand-written backward, called in reverse order."""
    layers = []
    for W, b in weights:
        linear = nn.Linear(W.shape[1], W.shape[0])
        linear.init_weights(W, b)
        layers += [linear, nn.ReLU()]
    layers.pop()  # no activation on the logits

    criterion, optimizer, losses = nn.CrossEntropyLoss(), Adam(layers, lr=0.01), []
    for x, y in batches(X, Y):
        for layer in layers:
            x = layer.forward(x)
        losses.append(criterion.forward(x, y))

        grad = criterion.backward()
        for layer in reversed(layers):
            grad = layer.backward(grad)
        optimizer.step()

    def predict(x):
        for layer in layers:
            x = layer.forward(x)
        return x.argmax(axis=1)
    return losses, predict


def train_with_autograd(X, Y, weights):
    """Layers only define forward. The engine records it and derives the backward pass."""
    engine = autograd.Autograd()
    layers = []
    for W, b in weights:
        linear = autograd.nn.Linear(W.shape[1], W.shape[0], engine)
        linear.W, linear.b = W, b[:, None]
        layers += [linear, autograd.nn.ReLU(engine)]
    layers.pop()

    criterion = autograd.nn.SoftmaxCrossEntropy(engine)
    optimizer, losses = Adam(layers, lr=0.01), []
    for x, y in batches(X, Y):
        engine.zero_grad()
        optimizer.zero_grad()
        for layer in layers:
            x = layer(x)
        losses.append(criterion(y, x)[0])
        criterion.backward()
        optimizer.step()

    def predict(x):
        for layer in layers:
            x = layer(x)
        engine.zero_grad()
        return x.argmax(axis=1)
    return losses, predict


def main():
    rng = np.random.default_rng(0)
    X, labels = make_spirals(rng)
    X_test, labels_test = make_spirals(rng)
    Y, weights = np.eye(3)[labels], initial_weights(rng)

    results = {}
    for name, train in [("layers", train_with_layers), ("autograd", train_with_autograd)]:
        losses, predict = train(X, Y, weights)
        accuracy = np.mean(predict(X_test) == labels_test)
        results[name] = losses
        print(f"{name:9s} first loss {losses[0]:.4f}   last loss {losses[-1]:.4f}   "
              f"test accuracy {accuracy:.1%}")

    gap = np.max(np.abs(np.subtract(results["layers"], results["autograd"])))
    print(f"largest loss difference over {STEPS} steps: {gap:.1e}")


if __name__ == "__main__":
    main()
