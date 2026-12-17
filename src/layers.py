
import numpy as np


class FullyConnected:
    """Fully connected layer: Y = XW + b."""

    def __init__(self, input_size, output_size, seed=2807):
        rng = np.random.default_rng(seed)

        self.W = rng.normal(
            0,
            np.sqrt(2.0 / input_size),
            size=(input_size, output_size)
        )
        self.b = np.zeros((1, output_size))

        self.X = None
        self.dW = None
        self.db = None

    def forward(self, X):
        self.X = X
        return X @ self.W + self.b

    def backward(self, dY):
        self.dW = self.X.T @ dY
        self.db = np.sum(dY, axis=0, keepdims=True)
        dX = dY @ self.W.T

        return dX


class ReLU:
    """ReLU activation: f(x) = max(0, x)."""

    def __init__(self):
        self.X = None

    def forward(self, X):
        self.X = X
        return np.maximum(0, X)

    def backward(self, dY):
        return dY * (self.X > 0)
