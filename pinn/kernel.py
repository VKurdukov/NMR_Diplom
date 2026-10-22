from __future__ import annotations

import numpy as np
import torch


def trapezoid_weights(x: np.ndarray) -> np.ndarray:
    """Quadrature weights for a non-uniform one-dimensional grid."""
    x = np.asarray(x, dtype=np.float64)
    weights = np.empty_like(x)
    weights[1:-1] = 0.5 * (x[2:] - x[:-2])
    weights[0] = 0.5 * (x[1] - x[0])
    weights[-1] = 0.5 * (x[-1] - x[-2])
    return weights


def nmr_kernel(
    field: np.ndarray,
    local_field: np.ndarray,
    larmor_field: float = 0.72525,
) -> np.ndarray:
    """Kernel used in the original diploma reconstruction scripts."""
    field = np.asarray(field, dtype=np.float64)[:, None]
    local_field = np.asarray(local_field, dtype=np.float64)[None, :]
    valid = local_field >= np.abs(field - larmor_field)
    safe_field = np.maximum(np.abs(field), 1e-12)
    safe_local = np.maximum(local_field, 1e-12)
    values = (field**2 - local_field**2 + larmor_field**2) / (
        safe_local * safe_field**2
    )
    return np.where(valid, values, 0.0)


def gaussian_blur_matrix(field: np.ndarray, sigma: float) -> np.ndarray:
    field = np.asarray(field, dtype=np.float64)
    delta = field[:, None] - field[None, :]
    blur = np.exp(-0.5 * (delta / sigma) ** 2)
    return blur / np.maximum(blur.sum(axis=1, keepdims=True), 1e-15)


def build_forward_matrix(
    field: np.ndarray,
    local_field: np.ndarray,
    larmor_field: float = 0.72525,
    gaussian_sigma: float | None = None,
) -> np.ndarray:
    """Build a quadrature-aware, Gaussian-broadened forward operator."""
    kernel = nmr_kernel(field, local_field, larmor_field)
    if gaussian_sigma is not None and gaussian_sigma > 0:
        kernel = gaussian_blur_matrix(field, gaussian_sigma) @ kernel
    return kernel * trapezoid_weights(local_field)[None, :]


def as_torch(array: np.ndarray, device: str = "cpu") -> torch.Tensor:
    return torch.as_tensor(array, dtype=torch.float64, device=device)


def build_cell_integrated_matrix(field: np.ndarray, local_field: np.ndarray,
                                 larmor_field: float = .72525) -> np.ndarray:
    """Integrate the SAME diploma kernel exactly for a piecewise-linear density.

    Each cell is cut at b=|B-B_L| rather than rounding that threshold to a grid
    node. The returned matrix ALREADY includes integration weights. This is not
    a B-spline model: the unknown function remains the neural representation.
    Refining this quadrature grid checks its approximation to the continuous NN.
    """
    grid = np.asarray(local_field, dtype=np.float64)
    if grid.ndim != 1 or len(grid) < 2 or grid[0] <= 0 or np.any(np.diff(grid) <= 0):
        raise ValueError("Cell integration requires a positive increasing local-field grid")
    b = np.asarray(field, dtype=np.float64)[:, None]
    if np.any(b <= 0) or not np.isfinite(b).all():
        raise ValueError("External fields must be finite and positive")
    u, v = grid[:-1][None, :], grid[1:][None, :]
    h = v - u
    lo = np.minimum(v, np.maximum(u, np.abs(b - larmor_field)))
    delta = v - lo
    logarithm = np.log1p(delta / lo)
    alpha, beta = 1 + larmor_field**2 / b**2, 1 / b**2
    # Integrals of K*(v-b)/h and K*(b-u)/h on [lo,v].
    left = (alpha*(v*logarithm-delta) - beta*(v*(v*v-lo*lo)/2-(v**3-lo**3)/3)) / h
    right = (alpha*(delta-u*logarithm) - beta*((v**3-lo**3)/3-u*(v*v-lo*lo)/2)) / h
    result = np.zeros((len(field), len(grid)))
    result[:, :-1] += left
    result[:, 1:] += right
    # Only floating roundoff can be negative in the diploma domain b<=0.2 T.
    if np.min(result) < -1e-9:
        raise ValueError("Kernel is not nonnegative on this field domain")
    return np.maximum(result, 0.)
