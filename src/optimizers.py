import numpy as np

class Param:
    """A trainable parameter and its gradient."""

    def __init__(self, data, name=None):
        self.data = np.array(data, dtype=float)
        self.grad = np.zeros_like(self.data)
        self.name = name

    def zero_grad(self):
        self.grad.fill(0.0)


class SGD:
    """Stochastic Gradient Descent with Momentum."""

    def __init__(self, params, lr=0.01, momentum=0.9):
        self.params = params
        self.lr = lr
        self.momentum = momentum

        self.velocity = [
            np.zeros_like(param.data) for param in params
        ]

    def step(self):
        for param, velocity in zip(self.params, self.velocity):
            velocity *= self.momentum
            velocity += param.grad

            param.data -= self.lr * velocity

    def zero_grad(self):
        for param in self.params:
            param.zero_grad()


class Adam:
    """Adam optimizer with bias correction."""

    def __init__(
        self,
        params,
        lr=0.001,
        beta1=0.9,
        beta2=0.999,
        eps=1e-8
    ):
        self.params = params
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps

        self.t = 0
        self.m = [np.zeros_like(p.data) for p in params]
        self.v = [np.zeros_like(p.data) for p in params]

    def step(self):
        self.t += 1

        for i, param in enumerate(self.params):
            grad = param.grad

            self.m[i] = (
                self.beta1 * self.m[i]
                + (1 - self.beta1) * grad
            )

            self.v[i] = (
                self.beta2 * self.v[i]
                + (1 - self.beta2) * (grad ** 2)
            )

            m_hat = self.m[i] / (1 - self.beta1 ** self.t)
            v_hat = self.v[i] / (1 - self.beta2 ** self.t)

            param.data -= (
                self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
            )

    def zero_grad(self):
        for param in self.params:
            param.zero_grad()


class StepLR:
    """Learning rate scheduler that decays LR every step_size steps."""

    def __init__(self, optimizer, step_size=10, gamma=0.1):
        if step_size <= 0:
            raise ValueError("step_size must be positive")
        if not 0 < gamma <= 1:
            raise ValueError("gamma must be in (0, 1]")

        self.optimizer = optimizer
        self.step_size = step_size
        self.gamma = gamma
        self.last_epoch = 0
        self.initial_lr = optimizer.lr

    def step(self):
        self.last_epoch += 1

        if self.last_epoch % self.step_size == 0:
            self.optimizer.lr *= self.gamma

    def get_lr(self):
        return self.optimizer.lr
