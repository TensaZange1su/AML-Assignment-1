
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


class Dropout:
    """Inverted Dropout with train and eval modes."""

    def __init__(self, p=0.5, seed=2807):
        if not 0 <= p < 1:
            raise ValueError("p must be in [0, 1)")

        self.p = p
        self.rng = np.random.default_rng(seed)
        self.mask = None
        self.training = True

    def forward(self, X, training=True):
        self.training = training

        if not training or self.p == 0:
            self.mask = None
            return X

        self.mask = (
            self.rng.random(X.shape) >= self.p
        ).astype(X.dtype) / (1.0 - self.p)

        return X * self.mask

    def backward(self, dY):
        if not self.training or self.p == 0:
            return dY

        return dY * self.mask


class BatchNorm1d:
    """Batch Normalization for inputs of shape (batch, features)."""

    def __init__(self, num_features, eps=1e-5, momentum=0.1):
        self.eps = eps
        self.momentum = momentum

        self.gamma = np.ones((1, num_features))
        self.beta = np.zeros((1, num_features))

        self.running_mean = np.zeros((1, num_features))
        self.running_var = np.ones((1, num_features))

        self.X_hat = None
        self.inv_std = None
        self.training = True

        self.dgamma = None
        self.dbeta = None

    def forward(self, X, training=True):
        self.training = training

        if training:
            mean = np.mean(X, axis=0, keepdims=True)
            var = np.var(X, axis=0, keepdims=True)

            self.running_mean = (
                (1 - self.momentum) * self.running_mean
                + self.momentum * mean
            )

            self.running_var = (
                (1 - self.momentum) * self.running_var
                + self.momentum * var
            )
        else:
            mean = self.running_mean
            var = self.running_var

        self.inv_std = 1.0 / np.sqrt(var + self.eps)
        self.X_hat = (X - mean) * self.inv_std

        return self.gamma * self.X_hat + self.beta

    def backward(self, dY):
        self.dgamma = np.sum(
            dY * self.X_hat,
            axis=0,
            keepdims=True
        )

        self.dbeta = np.sum(
            dY,
            axis=0,
            keepdims=True
        )

        if not self.training:
            return dY * self.gamma * self.inv_std

        N = dY.shape[0]
        dX_hat = dY * self.gamma

        dX = (self.inv_std / N) * (
            N * dX_hat
            - np.sum(dX_hat, axis=0, keepdims=True)
            - self.X_hat * np.sum(
                dX_hat * self.X_hat,
                axis=0,
                keepdims=True
            )
        )

        return dX
