import numpy as np
import pytest
from sklearn.cluster import estimate_bandwidth
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.metrics import homogeneity_score
from sklearn.preprocessing import StandardScaler

from meanshift import mean_shift


@pytest.fixture(scope="module")
def digits_pca_subset():
    """300 random 8x8 digit samples, standardized and reduced to 10 dims via PCA."""
    digits = load_digits()
    rng = np.random.default_rng(0)
    idx = rng.choice(len(digits.data), size=300, replace=False)
    X = StandardScaler().fit_transform(digits.data[idx])
    X = PCA(n_components=10, random_state=0).fit_transform(X)
    return X, digits.target[idx]

def test_digits_image_shape():
    assert load_digits().images.shape[1:] == (8, 8)

def test_digits_pca_clustering(digits_pca_subset):
    X, y = digits_pca_subset
    # estimate_bandwidth returns neighbor distance scale; scale down for Gaussian
    # kernel sigma so clusters do not collapse into a single cluster
    bw = 0.4 * estimate_bandwidth(X, quantile=0.05, random_state=0)
    centers, labels = mean_shift(X, bandwidth=bw)
    assert labels.shape == (len(X),)
    assert centers.shape == (labels.max() + 1, X.shape[1])
    assert 2 <= len(centers) <= len(X) // 2
    assert homogeneity_score(y, labels) > 0.2

def test_digits_full_64d_runs():
    X = load_digits().data[:100] / 16.0
    bw = estimate_bandwidth(X, quantile=0.3, random_state=0)
    centers, labels = mean_shift(X, bandwidth=bw, max_iter=50)
    assert centers.shape[1] == 64
    assert len(labels) == 100