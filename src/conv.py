
import numpy as np


def _pair(value):
    """Convert an integer or pair into a pair of integers."""
    if isinstance(value, int):
        return value, value
    if len(value) != 2:
        raise ValueError("Expected an integer or a pair of integers.")
    return int(value[0]), int(value[1])


def im2col(X, kernel_size, stride=1, padding=0):
    """
    Convert NCHW image batches into rows of flattened image patches.

    Returns:
        columns: (N * out_h * out_w, C * kh * kw)
        output_shape: (N, C, H, W, out_h, out_w)
    """
    if X.ndim != 4:
        raise ValueError("X must have shape (N, C, H, W).")

    kh, kw = _pair(kernel_size)
    sh, sw = _pair(stride)
    ph, pw = _pair(padding)

    if min(kh, kw, sh, sw) <= 0 or min(ph, pw) < 0:
        raise ValueError("Invalid kernel_size, stride, or padding.")

    N, C, H, W = X.shape

    out_h = (H + 2 * ph - kh) // sh + 1
    out_w = (W + 2 * pw - kw) // sw + 1

    if out_h <= 0 or out_w <= 0:
        raise ValueError("Kernel size is too large for the input.")

    X_padded = np.pad(
        X,
        ((0, 0), (0, 0), (ph, ph), (pw, pw)),
        mode="constant",
    )

    columns = np.empty(
        (N * out_h * out_w, C * kh * kw),
        dtype=X.dtype,
    )

    row = 0
    for n in range(N):
        for i in range(out_h):
            for j in range(out_w):
                patch = X_padded[
                    n,
                    :,
                    i * sh:i * sh + kh,
                    j * sw:j * sw + kw,
                ]
                columns[row] = patch.reshape(-1)
                row += 1

    return columns, (N, C, H, W, out_h, out_w)


def col2im(columns, input_shape, kernel_size, stride=1, padding=0):
    """Reconstruct input gradients by summing overlapping patches."""
    N, C, H, W, out_h, out_w = input_shape
    kh, kw = _pair(kernel_size)
    sh, sw = _pair(stride)
    ph, pw = _pair(padding)

    expected_shape = (N * out_h * out_w, C * kh * kw)
    if columns.shape != expected_shape:
        raise ValueError(
            f"Expected columns shape {expected_shape}, "
            f"got {columns.shape}."
        )

    padded = np.zeros(
        (N, C, H + 2 * ph, W + 2 * pw),
        dtype=columns.dtype,
    )

    row = 0
    for n in range(N):
        for i in range(out_h):
            for j in range(out_w):
                patch = columns[row].reshape(C, kh, kw)
                padded[
                    n,
                    :,
                    i * sh:i * sh + kh,
                    j * sw:j * sw + kw,
                ] += patch
                row += 1

    if ph == 0 and pw == 0:
        return padded

    return padded[:, :, ph:ph + H, pw:pw + W]


class Conv2d:
    """NumPy 2D convolution implemented using im2col."""

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride=1,
        padding=0,
        seed=2807,
    ):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = _pair(kernel_size)
        self.stride = _pair(stride)
        self.padding = _pair(padding)

        kh, kw = self.kernel_size
        rng = np.random.default_rng(seed)

        self.W = rng.normal(
            0,
            np.sqrt(2.0 / (in_channels * kh * kw)),
            size=(out_channels, in_channels, kh, kw),
        )
        self.b = np.zeros((out_channels,), dtype=float)

        self.X_shape = None
        self.columns = None
        self.output_shape = None

        self.dW = None
        self.db = None

    def forward(self, X):
        if X.ndim != 4 or X.shape[1] != self.in_channels:
            raise ValueError(
                "X must have shape (N, in_channels, H, W)."
            )

        columns, shape_info = im2col(
            X,
            self.kernel_size,
            self.stride,
            self.padding,
        )

        N, _, _, _, out_h, out_w = shape_info

        weights = self.W.reshape(self.out_channels, -1)
        output = columns @ weights.T + self.b

        output = output.reshape(
            N, out_h, out_w, self.out_channels
        ).transpose(0, 3, 1, 2)

        self.X_shape = shape_info
        self.columns = columns
        self.output_shape = output.shape

        return output

    def backward(self, dY):
        if self.columns is None:
            raise RuntimeError("Call forward before backward.")

        if dY.shape != self.output_shape:
            raise ValueError(
                f"Expected dY shape {self.output_shape}, got {dY.shape}."
            )

        N, _, _, _, out_h, out_w = self.X_shape

        dY_rows = dY.transpose(0, 2, 3, 1).reshape(
            N * out_h * out_w, self.out_channels
        )

        self.dW = (
            dY_rows.T @ self.columns
        ).reshape(self.W.shape)

        self.db = np.sum(dY_rows, axis=0)

        weights = self.W.reshape(self.out_channels, -1)
        dcolumns = dY_rows @ weights

        dX = col2im(
            dcolumns,
            self.X_shape,
            self.kernel_size,
            self.stride,
            self.padding,
        )

        return dX
