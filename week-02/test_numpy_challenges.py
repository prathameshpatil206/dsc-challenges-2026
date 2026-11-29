import numpy as np

from numpy_challenges import (
    ordinary_least_squares,
    pairwise_euclidean_distances,
    sobel_edge_magnitude,
)


def test_pairwise_distances():
    coordinates = np.array([[0.0, 0.0], [3.0, 4.0], [0.0, 4.0]])
    expected = np.array([[0.0, 5.0, 4.0], [5.0, 0.0, 3.0], [4.0, 3.0, 0.0]])
    np.testing.assert_allclose(pairwise_euclidean_distances(coordinates), expected)


def test_sobel_output_shape_and_values():
    image = np.zeros((5, 5), dtype=np.uint8)
    image[:, 2:] = 255
    result = sobel_edge_magnitude(image)
    assert result.shape == image.shape
    assert result.dtype == np.uint8
    assert result.max() > 0


def test_ordinary_least_squares():
    X = np.column_stack((np.ones(4), np.arange(4, dtype=float)))
    y = np.array([1.0, 3.0, 5.0, 7.0])
    weights = ordinary_least_squares(X, y)
    np.testing.assert_allclose(weights, [1.0, 2.0])
