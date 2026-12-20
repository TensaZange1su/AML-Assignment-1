import numpy as np
import pytest
import torch
import torch.nn.functional as F

from src.pooling import MaxPool2d


@pytest.mark.parametrize("stride", [1, 2])
def test_maxpool_forward_matches_pytorch(stride):
    np.random.seed(2807)

    X = np.random.randn(2, 3, 8, 8)

    pool = MaxPool2d(kernel_size=2, stride=stride)
    output_np = pool.forward(X)

    X_torch = torch.tensor(X, dtype=torch.float64)
    output_torch = F.max_pool2d(
        X_torch, kernel_size=2, stride=stride
    )

    np.testing.assert_allclose(
        output_np,
        output_torch.numpy(),
        atol=1e-12,
    )


@pytest.mark.parametrize("stride", [1, 2])
def test_maxpool_backward_matches_pytorch(stride):
    np.random.seed(2807)

    X = np.random.randn(2, 3, 8, 8)
    pool = MaxPool2d(kernel_size=2, stride=stride)

    output_np = pool.forward(X)
    dout = np.random.randn(*output_np.shape)

    dx_np = pool.backward(dout)

    X_torch = torch.tensor(
        X, dtype=torch.float64, requires_grad=True
    )
    output_torch = F.max_pool2d(
        X_torch, kernel_size=2, stride=stride
    )
    output_torch.backward(
        torch.tensor(dout, dtype=torch.float64)
    )

    np.testing.assert_allclose(
        dx_np,
        X_torch.grad.numpy(),
        atol=1e-12,
    )


def test_maxpool_backward_before_forward():
    pool = MaxPool2d(kernel_size=2)

    with pytest.raises(RuntimeError):
        pool.backward(np.ones((1, 1, 2, 2)))


def test_maxpool_invalid_input():
    pool = MaxPool2d(kernel_size=2)

    with pytest.raises(ValueError):
        pool.forward(np.random.randn(3, 8, 8))


def test_maxpool_invalid_gradient_shape():
    pool = MaxPool2d(kernel_size=2)
    pool.forward(np.random.randn(1, 1, 4, 4))

    with pytest.raises(ValueError):
        pool.backward(np.ones((1, 1, 1, 1)))