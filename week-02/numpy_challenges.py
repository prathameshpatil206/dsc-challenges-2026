"""Week 2 NumPy vectorization and linear-algebra exercises."""

import math
import time
from typing import Tuple

import numpy as np


def euclidean_norm_python(values: np.ndarray) -> float:
    """Calculate the Euclidean norm using a pure-Python loop."""
    total = 0.0
    for value in values.tolist():
        total += value * value
    return math.sqrt(total)


def euclidean_norm_numpy(values: np.ndarray) -> float:
    """Calculate the Euclidean norm with NumPy."""
    return float(np.linalg.norm(values))


def benchmark_euclidean_norm(size: int = 10_000_000) -> Tuple[float, float]:
    """Benchmark 10 million random values and return elapsed seconds."""
    values = np.random.default_rng(42).standard_normal(size)

    start = time.perf_counter()
    euclidean_norm_python(values)
    python_seconds = time.perf_counter() - start

    start = time.perf_counter()
    euclidean_norm_numpy(values)
    numpy_seconds = time.perf_counter() - start

    return python_seconds, numpy_seconds


def pairwise_euclidean_distances(
    coordinates: np.ndarray,
) -> np.ndarray:
    """Return the full N x N Euclidean distance matrix using broadcasting."""
    if coordinates.ndim != 2:
        raise ValueError("coordinates must be a two-dimensional array")

    differences = (
        coordinates[:, np.newaxis, :]
        - coordinates[np.newaxis, :, :]
    )
    return np.sqrt(np.sum(differences * differences, axis=2))


def sobel_edge_magnitude(image: np.ndarray) -> np.ndarray:
    """Apply 3 x 3 Sobel filters to a grayscale image using 2D slicing."""
    if image.ndim != 2:
        raise ValueError("image must be a two-dimensional grayscale array")

    padded = np.pad(image.astype(np.float64), 1, mode="edge")
    top = padded[:-2, :]
    middle = padded[1:-1, :]
    bottom = padded[2:, :]

    grad_x = (
        -top[:, :-2]
        + top[:, 2:]
        - 2.0 * middle[:, :-2]
        + 2.0 * middle[:, 2:]
        - bottom[:, :-2]
        + bottom[:, 2:]
    )
    grad_y = (
        -top[:, :-2]
        - 2.0 * top[:, 1:-1]
        - top[:, 2:]
        + bottom[:, :-2]
        + 2.0 * bottom[:, 1:-1]
        + bottom[:, 2:]
    )

    magnitude = np.sqrt(grad_x * grad_x + grad_y * grad_y)
    return np.clip(magnitude, 0, 255).astype(np.uint8)


def ordinary_least_squares(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Calculate OLS weights using pinv of X.T dot X and dot products."""
    if X.ndim != 2:
        raise ValueError("X must be a two-dimensional array")
    if y.ndim != 1:
        raise ValueError("y must be a one-dimensional array")
    if X.shape[0] != y.shape[0]:
        raise ValueError("X and y must contain the same number of rows")

    xtx = np.dot(X.T, X)
    xtx_inverse = np.linalg.pinv(xtx)
    xty = np.dot(X.T, y)
    return np.dot(xtx_inverse, xty)


if __name__ == "__main__":
    python_seconds, numpy_seconds = benchmark_euclidean_norm()
    print(f"Pure Python: {python_seconds:.4f} seconds")
    print(f"NumPy norm:  {numpy_seconds:.4f} seconds")

    coordinates = np.array([[0.0, 0.0], [3.0, 4.0], [0.0, 4.0]])
    print("\nPairwise distances:")
    print(pairwise_euclidean_distances(coordinates))

    X = np.column_stack((np.ones(4), np.arange(4, dtype=float)))
    y = np.array([1.0, 3.0, 5.0, 7.0])
    print("\nOLS weights:")
    print(ordinary_least_squares(X, y))
