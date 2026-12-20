
import numpy as np

from src.conv import Conv2d
from src.pooling import MaxPool2d
from src.layers import FullyConnected, ReLU
from src.optimizers import Param
from src.layers import Dropout


class NumPyCNN:
    """Two-convolution CNN for 32x32 RGB images."""

    def __init__(self, num_classes=43, seed=2807):
        self.conv1 = Conv2d(
            3, 16, kernel_size=3, padding=1, seed=seed
        )
        self.relu1 = ReLU()
        self.pool1 = MaxPool2d(2, 2)

        self.conv2 = Conv2d(
            16, 32, kernel_size=3, padding=1, seed=seed + 1
        )
        self.relu2 = ReLU()
        self.pool2 = MaxPool2d(2, 2)

        self.fc1 = FullyConnected(
            32 * 8 * 8, 256, seed=seed + 2
        )
        self.relu3 = ReLU()
        self.dropout = Dropout(p=0.5, seed=seed + 4)
        self.fc2 = FullyConnected(
            256, num_classes, seed=seed + 3
        )

        # Wrap layer parameters so the existing Adam optimizer
        # can update the actual arrays used by each layer.
        self.params = []

        for layer in (self.conv1, self.conv2, self.fc1, self.fc2):
            for attribute in ("W", "b"):
                param = Param(getattr(layer, attribute))
                setattr(layer, attribute, param.data)
                self.params.append((param, layer, attribute))

        self.trainable_params = [item[0] for item in self.params]

    def forward(self, X, training=True):
        if X.ndim != 4 or X.shape[1:] != (3, 32, 32):
            raise ValueError("Expected input shape (N, 3, 32, 32).")

        out = self.conv1.forward(X)
        out = self.relu1.forward(out)
        out = self.pool1.forward(out)

        out = self.conv2.forward(out)
        out = self.relu2.forward(out)
        out = self.pool2.forward(out)

        out = out.reshape(out.shape[0], -1)

        out = self.fc1.forward(out)
        out = self.relu3.forward(out)
        out = self.dropout.forward(out, training=training)
        out = self.fc2.forward(out)

        return out

    def backward(self, d_logits):
        grad = self.fc2.backward(d_logits)
        grad = self.dropout.backward(grad)
        grad = self.relu3.backward(grad)
        grad = self.fc1.backward(grad)

        grad = grad.reshape(-1, 32, 8, 8)

        grad = self.pool2.backward(grad)
        grad = self.relu2.backward(grad)
        grad = self.conv2.backward(grad)

        grad = self.pool1.backward(grad)
        grad = self.relu1.backward(grad)
        grad = self.conv1.backward(grad)

        # Copy gradients into Param objects for the optimizer.
        layers = (self.conv1, self.conv2, self.fc1, self.fc2)

        for param, layer, attribute in self.params:
            gradient_name = "d" + attribute
            param.grad[...] = getattr(layer, gradient_name)

        return grad

    def zero_grad(self):
        for param in self.trainable_params:
            param.zero_grad()
