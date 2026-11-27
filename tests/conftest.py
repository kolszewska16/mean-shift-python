"""Shared fixtures for basic tests."""

import numpy as np
import pytest
from data_generator import make_blobs_2d

TWO_BLOB_CENTERS = [[0, 0], [7, 7]]
THREE_BLOB_CENTERS = [[0, 0], [5, 5], [0, 6]]

@pytest.fixture
def two_blobs():
    """Two clearly separated 2D clusters (50 points each) with true labels: (X, y)."""
    return make_blobs_2d(TWO_BLOB_CENTERS, n_per_blob=50, std=0.3, seed=3)

@pytest.fixture
def three_blobs():
    """Three 2D clusters (40 points each) with true labels: (X, y)."""
    return make_blobs_2d(THREE_BLOB_CENTERS, n_per_blob=40, std=0.4, seed=3)