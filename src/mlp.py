
import numpy as np

from src.layers import FullyConnected, ReLU, Dropout, BatchNorm1d
from src.losses import SoftmaxCrossEntropy, L2Regularization
from src.optimizers import Param


class NumPyMLP:
    """Fully connected neural network implemented with NumPy."""

    def __init__(
        self,
        input_size=3 * 32 * 32,
        hidden_size=170,
        num_classes=43,
        dropout_p=0.3,
        l2_strength=1e-4,
        seed=2807
    ):
        self.fc1 = FullyConnected(input_size, hidden_size, seed=seed)
        self.bn1 = BatchNorm1d(hidden_size)
        self.relu1 = ReLU()
        self.dropout = Dropout(p=dropout_p, seed=seed)

        self.fc2 = FullyConnected(hidden_size, hidden_size, seed=seed + 1)
        self.bn2 = BatchNorm1d(hidden_size)
        self.relu2 = ReLU()

        self.fc3 = FullyConnected(hidden_size, num_classes, seed=seed + 2)

        self.loss_fn = SoftmaxCrossEntropy()
        self.l2 = L2Regularization(strength=l2_strength)

        # Connect layer parameters to optimizer parameters.
        self.bindings = []
        self.params = []

        for layer, name in [
            (self.fc1, "fc1"),
            (self.bn1, "bn1"),
            (self.fc2, "fc2"),
            (self.bn2, "bn2"),
            (self.fc3, "fc3")
        ]:
            for attr in ("W", "b", "gamma", "beta"):
                if hasattr(layer, attr):
                    param = Param(
                        getattr(layer, attr),
                        name=f"{name}.{attr}"
                    )
                    self.params.append(param)
                    self.bindings.append((param, layer, attr))

    def _sync_to_layers(self):
        for param, layer, attr in self.bindings:
            setattr(layer, attr, param.data)

    def forward(self, X, training=True):
        self._sync_to_layers()

        X = X.reshape(X.shape[0], -1)

        X = self.fc1.forward(X)
        X = self.bn1.forward(X, training=training)
        X = self.relu1.forward(X)
        X = self.dropout.forward(X, training=training)

        X = self.fc2.forward(X)
        X = self.bn2.forward(X, training=training)
        X = self.relu2.forward(X)

        return self.fc3.forward(X)

    def compute_loss(self, logits, labels):
        data_loss = self.loss_fn.forward(logits, labels)

        weights = [
            self.fc1.W,
            self.fc2.W,
            self.fc3.W
        ]

        reg_loss = self.l2.forward(weights)

        return data_loss + reg_loss

    def backward(self):
        dX = self.loss_fn.backward()

        dX = self.fc3.backward(dX)
        dX = self.relu2.backward(dX)
        dX = self.bn2.backward(dX)
        dX = self.fc2.backward(dX)

        dX = self.dropout.backward(dX)
        dX = self.relu1.backward(dX)
        dX = self.bn1.backward(dX)
        self.fc1.backward(dX)

        # Collect gradients for optimizer parameters.
        for param, layer, attr in self.bindings:
            if attr == "W":
                param.grad = getattr(layer, "dW").copy()
            elif attr == "b":
                param.grad = getattr(layer, "db").copy()
            elif attr == "gamma":
                param.grad = layer.dgamma.copy()
            elif attr == "beta":
                param.grad = layer.dbeta.copy()

        # Add L2 gradients to weight gradients only.
        weight_layers = [self.fc1, self.fc2, self.fc3]
        reg_grads = self.l2.backward(
            [layer.W for layer in weight_layers]
        )

        for param, layer, attr in self.bindings:
            if attr == "W":
                index = weight_layers.index(layer)
                param.grad += reg_grads[index]

    def predict(self, X):
        logits = self.forward(X, training=False)
        return np.argmax(logits, axis=1)
