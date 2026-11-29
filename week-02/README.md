# Week 2 - NumPy Vectorization and Linear Algebra

This sprint demonstrates NumPy broadcasting and linear algebra for common data
science operations.

## Files

- `numpy_challenges.py` - reusable implementations and a runnable benchmark
- `week2_numpy_practice.ipynb` - notebook suitable for Google Colab
- `test_numpy_challenges.py` - focused tests

## Run locally

```powershell
python numpy_challenges.py
python -m pytest test_numpy_challenges.py -q
```

## Tasks

1. Compare a pure-Python Euclidean norm loop with `numpy.linalg.norm`.
2. Calculate an all-pairs Euclidean distance matrix with broadcasting.
3. Apply a 3 x 3 Sobel filter using 2D slicing.
4. Solve ordinary least squares using `numpy.linalg.pinv` and `numpy.dot`.
