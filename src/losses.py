
import numpy as np


class SoftmaxCrossEntropy:
    """Numerically stable Softmax Cross-Entropy loss."""

    def __init__(self):
        self.probabilities = None
        self.labels = None

    def forward(self, logits, labels):
        """
        logits: shape (batch_size, num_classes)
        labels: integer class labels, shape (batch_size,)
        """
        shifted_logits = logits - np.max(
            logits, axis=1, keepdims=True
        )

        exp_logits = np.exp(shifted_logits)
        self.probabilities = exp_logits / np.sum(
            exp_logits, axis=1, keepdims=True
        )

        self.labels = labels
        batch_size = logits.shape[0]

        correct_log_probs = -np.log(
            self.probabilities[
                np.arange(batch_size), labels
            ] + 1e-12
        )

        return np.mean(correct_log_probs)

    def backward(self):
        """Gradient of loss with respect to logits."""
        batch_size = self.probabilities.shape[0]

        d_logits = self.probabilities.copy()
        d_logits[np.arange(batch_size), self.labels] -= 1

        return d_logits / batch_size


class L2Regularization:
    """L2 regularization for weight matrices."""

    def __init__(self, strength=1e-4):
        self.strength = strength

    def forward(self, weights):
        """
        weights: list of weight matrices.
        Biases should not be included.
        """
        return 0.5 * self.strength * sum(
            np.sum(W ** 2) for W in weights
        )

    def backward(self, weights):
        """Gradient of L2 regularization for each weight matrix."""
        return [
            self.strength * W for W in weights
        ]
