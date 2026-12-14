"""Simple 2D data generator for testing the algorithm."""

import numpy as np


def make_blobs_2d(centers, n_per_blob=50, std=0.5, seed=None):
    """Return (X, y): 2D points drawn from a normal distribution around the
    given centers, plus the true cluster labels."""
    centers = np.asarray(centers, dtype=float)
    if centers.ndim != 2 or centers.shape[1] != 2:
        raise ValueError("centers must have shape (k, 2)")
    rng = np.random.default_rng(seed)
    X = np.vstack([rng.normal(c, std, size=(n_per_blob, 2)) for c in centers])
    y = np.repeat(np.arange(len(centers)), n_per_blob)
    return X, y