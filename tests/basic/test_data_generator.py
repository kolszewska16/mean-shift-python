"""The 2D data generator."""

import numpy as np
import pytest

from data_generator import make_blobs_2d


def test_shapes_and_labels():
    X, y = make_blobs_2d([[0, 0], [5, 5]], n_per_blob=30, seed=1)
    assert X.shape == (60, 2)
    assert y.shape == (60,)
    assert set(y) == {0, 1}

def test_seed_gives_reproducible_data():
    a, _ = make_blobs_2d([[0, 0]], seed=7)
    b, _ = make_blobs_2d([[0, 0]], seed=7)
    assert np.array_equal(a, b)

def test_blob_mean_close_to_center():
    X, _ = make_blobs_2d([[10, -3]], n_per_blob=500, std=0.5, seed=2)
    assert X.mean(axis=0) == pytest.approx([10, -3], abs=0.1)

@pytest.mark.parametrize("bad", [[1, 2, 3], [[1, 2, 3]], [[[0, 0]]]])
def test_invalid_centers(bad):
    with pytest.raises(ValueError):
        make_blobs_2d(bad)