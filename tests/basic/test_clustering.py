"""Basic behavior of fit() on simple data."""
"""Podstawowe zachowanie mean_shift() na prostych danych."""

import numpy as np

from meanshift import flat_kernel, mean_shift


def test_returns_centers_and_labels(two_blobs):
    X, _ = two_blobs
    centers, labels = mean_shift(X, bandwidth=1.0)
    assert centers.ndim == 2 and centers.shape[1] == X.shape[1]
    assert labels.shape == (len(X),)
    assert set(labels) == set(range(len(centers)))

def test_finds_two_clusters(two_blobs):
    X, true = two_blobs
    centers, labels = mean_shift(X, bandwidth=1.0)
    assert len(centers) == 2
    for k in np.unique(true):
        assert len(set(labels[true == k])) == 1
    assert len(set(labels)) == 2

def test_centers_close_to_true_means(two_blobs):
    X, true = two_blobs
    centers, _ = mean_shift(X, bandwidth=1.0)
    for k in np.unique(true):
        mean = X[true == k].mean(axis=0)
        assert np.min(np.linalg.norm(centers - mean, axis=1)) < 0.3

def test_flat_kernel_also_works(two_blobs):
    X, _ = two_blobs
    centers, _ = mean_shift(X, bandwidth=1.5, kernel=flat_kernel)
    assert len(centers) == 2

def test_huge_bandwidth_gives_one_cluster(two_blobs):
    X, _ = two_blobs
    centers, _ = mean_shift(X, bandwidth=100)
    assert len(centers) == 1

def test_tiny_bandwidth_gives_cluster_per_point():
    X = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]])
    centers, _ = mean_shift(X, bandwidth=0.1)
    assert len(centers) == 3