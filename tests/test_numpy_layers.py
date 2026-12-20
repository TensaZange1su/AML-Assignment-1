import numpy as np
import pytest

from src.layers import FullyConnected, ReLU, Dropout, BatchNorm1d
from src.losses import SoftmaxCrossEntropy, L2Regularization
from src.optimizers import Param, SGD, Adam, StepLR


def test_fully_connected_forward():
    layer = FullyConnected(3, 2, seed=2807)
    X = np.array([[1.0, 2.0, 3.0], [-1.0, 0.0, 1.0]])

    output = layer.forward(X)

    assert output.shape == (2, 2)
    np.testing.assert_allclose(output, X @ layer.W + layer.b)


def test_fully_connected_backward():
    layer = FullyConnected(3, 2, seed=2807)
    X = np.array([[0.2, -0.4, 0.7], [1.0, 0.5, -0.3]])
    dY = np.array([[0.3, -0.2], [0.1, 0.4]])

    layer.forward(X)
    dX = layer.backward(dY)

    np.testing.assert_allclose(dX, dY @ layer.W.T)
    np.testing.assert_allclose(layer.dW, X.T @ dY)
    np.testing.assert_allclose(
        layer.db, np.sum(dY, axis=0, keepdims=True)
    )


def test_relu_forward_and_backward():
    layer = ReLU()
    X = np.array([[-2.0, 0.0, 3.0], [1.0, -1.0, 0.5]])
    dY = np.ones_like(X)

    output = layer.forward(X)
    dX = layer.backward(dY)

    np.testing.assert_array_equal(
        output, [[0.0, 0.0, 3.0], [1.0, 0.0, 0.5]]
    )
    np.testing.assert_array_equal(
        dX, [[0.0, 0.0, 1.0], [1.0, 0.0, 1.0]]
    )


def test_dropout_training_mask_and_backward():
    layer = Dropout(p=0.5, seed=2807)
    X = np.ones((100, 100))

    output = layer.forward(X, training=True)
    dX = layer.backward(np.ones_like(X))

    assert layer.mask is not None
    assert set(np.unique(output)).issubset({0.0, 2.0})
    np.testing.assert_array_equal(dX, layer.mask)


def test_dropout_eval_mode_is_identity():
    layer = Dropout(p=0.5, seed=2807)
    X = np.arange(12, dtype=float).reshape(3, 4)

    output = layer.forward(X, training=False)
    dX = layer.backward(np.ones_like(X))

    np.testing.assert_array_equal(output, X)
    np.testing.assert_array_equal(dX, np.ones_like(X))
    assert layer.mask is None


def test_batchnorm_training_forward_and_running_stats():
    layer = BatchNorm1d(3, momentum=0.1)
    X = np.array([
        [1.0, 2.0, 3.0],
        [3.0, 4.0, 7.0],
        [5.0, 6.0, 11.0],
    ])

    output = layer.forward(X, training=True)

    np.testing.assert_allclose(
        output.mean(axis=0), np.zeros(3), atol=1e-10
    )
    np.testing.assert_allclose(
        output.var(axis=0), np.ones(3), atol=1e-4
    )
    np.testing.assert_allclose(
        layer.running_mean, 0.1 * X.mean(axis=0, keepdims=True)
    )


def test_batchnorm_backward_shapes_and_finite_values():
    layer = BatchNorm1d(3)
    X = np.array([
        [1.0, 2.0, 3.0],
        [3.0, 5.0, 7.0],
        [5.0, 8.0, 11.0],
    ])
    dY = np.array([
        [0.2, 0.1, -0.3],
        [0.4, -0.2, 0.5],
        [-0.1, 0.3, 0.2],
    ])

    layer.forward(X, training=True)
    dX = layer.backward(dY)

    assert dX.shape == X.shape
    assert layer.dgamma.shape == (1, 3)
    assert layer.dbeta.shape == (1, 3)
    assert np.all(np.isfinite(dX))


def test_batchnorm_eval_does_not_update_running_stats():
    layer = BatchNorm1d(2)
    layer.forward(np.array([[1.0, 2.0], [3.0, 4.0]]), training=True)

    old_mean = layer.running_mean.copy()
    old_var = layer.running_var.copy()

    layer.forward(np.array([[10.0, 20.0], [30.0, 40.0]]), training=False)

    np.testing.assert_array_equal(layer.running_mean, old_mean)
    np.testing.assert_array_equal(layer.running_var, old_var)


def test_softmax_cross_entropy_is_numerically_stable():
    loss_fn = SoftmaxCrossEntropy()
    logits = np.array([
        [1000.0, 1001.0, 999.0],
        [-1000.0, -999.0, -1001.0],
    ])
    labels = np.array([1, 0])

    loss = loss_fn.forward(logits, labels)
    gradient = loss_fn.backward()

    assert np.isfinite(loss)
    assert gradient.shape == logits.shape
    np.testing.assert_allclose(
        gradient.sum(axis=1), np.zeros(2), atol=1e-12
    )


def test_softmax_cross_entropy_gradient():
    loss_fn = SoftmaxCrossEntropy()
    logits = np.array([[0.2, -0.1, 0.7], [0.5, 0.3, -0.2]])
    labels = np.array([2, 0])

    loss_fn.forward(logits, labels)
    analytical = loss_fn.backward()

    numerical = np.zeros_like(logits)
    eps = 1e-5

    for i in range(logits.shape[0]):
        for j in range(logits.shape[1]):
            plus = logits.copy()
            minus = logits.copy()
            plus[i, j] += eps
            minus[i, j] -= eps

            loss_plus = SoftmaxCrossEntropy().forward(plus, labels)
            loss_minus = SoftmaxCrossEntropy().forward(minus, labels)
            numerical[i, j] = (loss_plus - loss_minus) / (2 * eps)

    np.testing.assert_allclose(
        analytical, numerical, rtol=1e-5, atol=1e-7
    )


def test_l2_regularization_forward_and_backward():
    regularizer = L2Regularization(strength=0.1)
    weights = [
        np.array([[1.0, 2.0], [3.0, 4.0]]),
        np.array([[2.0, -1.0]]),
    ]

    loss = regularizer.forward(weights)
    gradients = regularizer.backward(weights)

    expected_loss = 0.05 * sum(np.sum(W ** 2) for W in weights)

    assert loss == pytest.approx(expected_loss)
    assert len(gradients) == len(weights)

    for gradient, weight in zip(gradients, weights):
        np.testing.assert_allclose(gradient, 0.1 * weight)


def test_sgd_with_momentum():
    param = Param([1.0])
    optimizer = SGD([param], lr=0.1, momentum=0.9)

    param.grad[:] = 0.5
    optimizer.step()
    assert param.data[0] == pytest.approx(0.95)

    param.grad[:] = 0.5
    optimizer.step()
    assert param.data[0] == pytest.approx(0.855)


def test_adam_first_update():
    param = Param([1.0])
    optimizer = Adam([param], lr=0.01)

    param.grad[:] = 0.5
    optimizer.step()

    assert param.data[0] == pytest.approx(0.99, abs=1e-7)
    assert optimizer.t == 1


def test_optimizer_zero_grad():
    param = Param([1.0, 2.0])
    optimizer = SGD([param])

    param.grad[:] = [0.5, -0.5]
    optimizer.zero_grad()

    np.testing.assert_array_equal(param.grad, np.zeros(2))


def test_step_lr_scheduler():
    param = Param([1.0])
    optimizer = SGD([param], lr=0.1)
    scheduler = StepLR(optimizer, step_size=2, gamma=0.5)

    scheduler.step()
    assert scheduler.get_lr() == pytest.approx(0.1)

    scheduler.step()
    assert scheduler.get_lr() == pytest.approx(0.05)

def test_fully_connected_gradient_numerical():
    layer = FullyConnected(2, 2, seed=2807)
    X = np.array([[0.2, -0.4], [0.7, 0.3]])
    dY = np.array([[0.5, -0.2], [0.1, 0.4]])

    layer.forward(X)
    analytical = layer.backward(dY)

    numerical = np.zeros_like(X)
    eps = 1e-5

    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            plus = X.copy()
            minus = X.copy()
            plus[i, j] += eps
            minus[i, j] -= eps

            loss_plus = np.sum(layer.forward(plus) * dY)
            loss_minus = np.sum(layer.forward(minus) * dY)

            numerical[i, j] = (loss_plus - loss_minus) / (2 * eps)

    np.testing.assert_allclose(
        analytical, numerical, rtol=1e-5, atol=1e-7
    )


def test_batchnorm_input_gradient_numerical():
    layer = BatchNorm1d(2)
    X = np.array([
        [0.2, -0.4],
        [0.7, 0.3],
        [-0.5, 0.8],
    ])
    dY = np.array([
        [0.5, -0.2],
        [0.1, 0.4],
        [-0.3, 0.2],
    ])

    layer.forward(X, training=True)
    analytical = layer.backward(dY)

    numerical = np.zeros_like(X)
    eps = 1e-5

    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            plus = X.copy()
            minus = X.copy()
            plus[i, j] += eps
            minus[i, j] -= eps

            output_plus = layer.forward(plus, training=True)
            output_minus = layer.forward(minus, training=True)

            loss_plus = np.sum(output_plus * dY)
            loss_minus = np.sum(output_minus * dY)

            numerical[i, j] = (loss_plus - loss_minus) / (2 * eps)

    np.testing.assert_allclose(
        analytical, numerical, rtol=1e-5, atol=1e-7
    )