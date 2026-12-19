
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

    def train_batch(self, X, y, optimizer):
        """Run one training step."""
        logits = self.forward(X, training=True)
        loss = self.compute_loss(logits, y)

        self.backward()
        optimizer.step()

        return float(loss)

    def evaluate(self, X, y, batch_size=256):
        """Evaluate loss and accuracy using mini-batches."""
        X = np.asarray(X)
        y = np.asarray(y, dtype=np.int64)

        if len(X) != len(y) or len(X) == 0:
            raise ValueError("Invalid evaluation data.")

        total_loss = 0.0
        correct = 0

        for start in range(0, len(X), batch_size):
            X_batch = X[start:start + batch_size]
            y_batch = y[start:start + batch_size]

            logits = self.forward(X_batch, training=False)
            loss = self.compute_loss(logits, y_batch)

            predictions = np.argmax(logits, axis=1)

            total_loss += loss * len(y_batch)
            correct += np.sum(predictions == y_batch)

        return {
            "loss": float(total_loss / len(X)),
            "accuracy": float(correct / len(X))
        }

    def fit(
            self,
            X,
            y,
            optimizer,
            epochs=20,
            batch_size=32,
            seed=2807,
            validation_data=None,
            verbose=True
    ):
        """Train the model and restore the best validation checkpoint."""
        X = np.asarray(X)
        y = np.asarray(y, dtype=np.int64)

        if len(X) != len(y):
            raise ValueError("X and y must have the same length.")

        if len(X) == 0 or batch_size <= 0 or epochs <= 0:
            raise ValueError("Invalid training data or parameters.")

        rng = np.random.default_rng(seed)

        history = {
            "train_loss": [],
            "train_accuracy": [],
            "val_loss": [],
            "val_accuracy": []
        }

        best_val_accuracy = -1.0
        best_params = None
        best_bn_stats = None
        best_epoch = None

        for epoch in range(1, epochs + 1):
            indices = rng.permutation(len(X))

            batches = [
                indices[i:i + batch_size]
                for i in range(0, len(X), batch_size)
            ]

            if len(batches) > 1 and len(batches[-1]) == 1:
                batches[-2] = np.concatenate([batches[-2], batches[-1]])
                batches.pop()

            batch_losses = []

            for batch_indices in batches:
                loss = self.train_batch(
                    X[batch_indices],
                    y[batch_indices],
                    optimizer
                )
                batch_losses.append(loss)

            train_metrics = self.evaluate(X, y)

            history["train_loss"].append(float(np.mean(batch_losses)))
            history["train_accuracy"].append(train_metrics["accuracy"])

            if validation_data is not None:
                X_val, y_val = validation_data
                val_metrics = self.evaluate(X_val, y_val)

                history["val_loss"].append(val_metrics["loss"])
                history["val_accuracy"].append(val_metrics["accuracy"])

                if val_metrics["accuracy"] > best_val_accuracy:
                    best_val_accuracy = val_metrics["accuracy"]
                    best_epoch = epoch

                    best_params = [
                        param.data.copy()
                        for param in self.params
                    ]

                    best_bn_stats = [
                        (
                            self.bn1.running_mean.copy(),
                            self.bn1.running_var.copy()
                        ),
                        (
                            self.bn2.running_mean.copy(),
                            self.bn2.running_var.copy()
                        )
                    ]

            if verbose:
                message = (
                    f"Epoch {epoch:02d}/{epochs} | "
                    f"Loss: {history['train_loss'][-1]:.4f} | "
                    f"Accuracy: {train_metrics['accuracy']:.2%}"
                )

                if validation_data is not None:
                    message += (
                        f" | Val Loss: {history['val_loss'][-1]:.4f}"
                        f" | Val Accuracy: "
                        f"{history['val_accuracy'][-1]:.2%}"
                    )

                print(message)

        if best_params is not None:
            for param, best_data in zip(self.params, best_params):
                param.data[...] = best_data

            self.bn1.running_mean[...] = best_bn_stats[0][0]
            self.bn1.running_var[...] = best_bn_stats[0][1]

            self.bn2.running_mean[...] = best_bn_stats[1][0]
            self.bn2.running_var[...] = best_bn_stats[1][1]

            history["best_epoch"] = best_epoch
            history["best_val_accuracy"] = best_val_accuracy

            if verbose:
                print(
                    f"\nBest checkpoint restored: "
                    f"epoch {best_epoch}, "
                    f"validation accuracy {best_val_accuracy:.2%}"
                )

        return history


    def predict(self, X):
        logits = self.forward(X, training=False)
        return np.argmax(logits, axis=1)
