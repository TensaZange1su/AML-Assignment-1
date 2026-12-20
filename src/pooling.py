
import numpy as np


def _pair(value):
    """Convert an integer or pair into a pair of integers."""
    if isinstance(value, int):
        return value, value

    if len(value) != 2:
        raise ValueError("Expected an integer or a pair.")

    return tuple(value)


class MaxPool2d:
    """2D max pooling for NCHW inputs."""

    def __init__(self, kernel_size=2, stride=None):
        self.kernel_size = _pair(kernel_size)
        self.stride = (
            self.kernel_size if stride is None else _pair(stride)
        )

        if any(v <= 0 for v in self.kernel_size):
            raise ValueError("kernel_size must be positive.")

        if any(v <= 0 for v in self.stride):
            raise ValueError("stride must be positive.")

        self.input_shape = None
        self.argmax = None
        self.output_shape = None

    def forward(self, X):
        """
        X: input tensor with shape (N, C, H, W).
        Returns: pooled tensor with shape (N, C, out_h, out_w).
        """
        if X.ndim != 4:
            raise ValueError("Input must have NCHW shape.")

        N, C, H, W = X.shape
        kh, kw = self.kernel_size
        sh, sw = self.stride

        out_h = (H - kh) // sh + 1
        out_w = (W - kw) // sw + 1

        if out_h <= 0 or out_w <= 0:
            raise ValueError("Kernel size is larger than the input.")

        self.input_shape = X.shape

        # Extract sliding windows without Python loops over pixels.
        windows = np.lib.stride_tricks.sliding_window_view(
            X,
            window_shape=(kh, kw),
            axis=(2, 3),
        )

        windows = windows[:, :, ::sh, ::sw, :, :]
        windows = windows[:, :, :out_h, :out_w, :, :]

        # Flatten each pooling window.
        windows_flat = windows.reshape(
            N, C, out_h, out_w, kh * kw
        )

        self.argmax = np.argmax(windows_flat, axis=-1)

        output = np.max(windows_flat, axis=-1)
        self.output_shape = output.shape

        return output

    def backward(self, dY):
        if self.argmax is None:
            raise RuntimeError("Call forward before backward.")

        if dY.shape != self.output_shape:
            raise ValueError("Gradient shape does not match output shape.")

        N, C, H, W = self.input_shape
        _, _, out_h, out_w = dY.shape
        kh, kw = self.kernel_size
        sh, sw = self.stride

        dX = np.zeros(self.input_shape, dtype=dY.dtype)

        rows = np.arange(out_h) * sh
        cols = np.arange(out_w) * sw
        row_grid, col_grid = np.meshgrid(rows, cols, indexing="ij")

        max_rows = row_grid[None, None, :, :] + self.argmax // kw
        max_cols = col_grid[None, None, :, :] + self.argmax % kw

        n_idx = np.broadcast_to(
            np.arange(N)[:, None, None, None], dY.shape
        )
        c_idx = np.broadcast_to(
            np.arange(C)[None, :, None, None], dY.shape
        )

        np.add.at(
            dX,
            (n_idx, c_idx, max_rows, max_cols),
            dY,
        )

        return dX
