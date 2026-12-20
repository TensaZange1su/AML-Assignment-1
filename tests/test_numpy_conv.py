import numpy as np
import torch
import torch.nn.functional as F

from src.conv import Conv2d


def test_conv2d_forward_matches_pytorch():
    np.random.seed(2807)
    X = np.random.randn(2, 3, 8, 9)

    layer = Conv2d(3, 4, kernel_size=(3, 2), stride=(2, 1), padding=(1, 0))
    output_np = layer.forward(X)

    output_torch = F.conv2d(
        torch.tensor(X, dtype=torch.float64),
        torch.tensor(layer.W, dtype=torch.float64),
        torch.tensor(layer.b, dtype=torch.float64),
        stride=layer.stride,
        padding=layer.padding,
    )

    np.testing.assert_allclose(
        output_np, output_torch.numpy(), atol=1e-6
    )


def test_conv2d_backward_matches_pytorch():
    np.random.seed(2807)
    X = np.random.randn(2, 3, 8, 9)

    layer = Conv2d(3, 4, kernel_size=(3, 2), stride=(2, 1), padding=(1, 0))
    output_np = layer.forward(X)
    dY = np.random.randn(*output_np.shape)

    x_t = torch.tensor(X, dtype=torch.float64, requires_grad=True)
    w_t = torch.tensor(layer.W, dtype=torch.float64, requires_grad=True)
    b_t = torch.tensor(layer.b, dtype=torch.float64, requires_grad=True)

    output_t = F.conv2d(
        x_t, w_t, b_t,
        stride=layer.stride,
        padding=layer.padding,
    )
    output_t.backward(torch.tensor(dY, dtype=torch.float64))

    dX_np = layer.backward(dY)

    np.testing.assert_allclose(dX_np, x_t.grad.numpy(), atol=1e-6)
    np.testing.assert_allclose(layer.dW, w_t.grad.numpy(), atol=1e-6)
    np.testing.assert_allclose(layer.db, b_t.grad.numpy(), atol=1e-6)


def test_conv2d_numerical_gradients():
    np.random.seed(2807)
    X = np.random.randn(1, 1, 4, 4)
    layer = Conv2d(1, 2, kernel_size=2)

    output = layer.forward(X)
    dY = np.random.randn(*output.shape)

    layer.forward(X)
    dX = layer.backward(dY)
    dW = layer.dW.copy()
    db = layer.db.copy()

    eps = 1e-6

    def numerical_gradient(array, objective):
        grad = np.zeros_like(array)

        for idx in np.ndindex(array.shape):
            original = array[idx]

            array[idx] = original + eps
            plus = objective()

            array[idx] = original - eps
            minus = objective()

            array[idx] = original
            grad[idx] = (plus - minus) / (2 * eps)

        return grad

    def objective():
        return np.sum(layer.forward(X) * dY)

    dX_num = numerical_gradient(X, objective)
    dW_num = numerical_gradient(layer.W, objective)
    db_num = numerical_gradient(layer.b, objective)

    np.testing.assert_allclose(dX, dX_num, atol=1e-6)
    np.testing.assert_allclose(dW, dW_num, atol=1e-6)
    np.testing.assert_allclose(db, db_num, atol=1e-6)