from urllib.error import URLError

import numpy as np
import pytest
from sklearn.cluster import estimate_bandwidth
from sklearn.datasets import fetch_openml
from sklearn.decomposition import PCA
from sklearn.metrics import homogeneity_score

from meanshift import mean_shift

N_SAMPLES = 300


@pytest.fixture(scope="module")
def mnist_subset():
    """N_SAMPLES random 28x28 MNIST images with pixel values scaled to [0, 1].

    Downloaded from OpenML on first run (~15 MB) and cached locally
    (~/scikit_learn_data). Skips tests when unavailable offline.
    """
    
    try:
        mnist = fetch_openml("mnist_784", version=1, as_frame=False, parser="liac-arff")
    except (OSError, URLError, TimeoutError, ValueError) as exc:
        pytest.skip(f"Failed to fetch MNIST: {exc}")

    rng = np.random.default_rng(0)
    idx = rng.choice(len(mnist.data), size=N_SAMPLES, replace=False)
    X = mnist.data[idx].astype(float) / 255.0
    y = mnist.target[idx].astype(int)
    return X, y

def test_mnist_dimensionality(mnist_subset):
    X, y = mnist_subset
    assert X.shape == (N_SAMPLES, 784)  # 28 * 28
    assert y.shape == (N_SAMPLES,)
    assert X.min() >= 0.0 and X.max() <= 1.0
    assert set(y) <= set(range(10))

def test_mnist_pca_clustering(mnist_subset):
    X, y = mnist_subset
    Xp = PCA(n_components=10, random_state=0).fit_transform(X)
    # neighbor distance scale -> Gaussian kernel sigma (otherwise 1 cluster or 270+ micro-clusters)
    bw = 0.3 * estimate_bandwidth(Xp, quantile=0.05, random_state=0)
    centers, labels = mean_shift(Xp, bandwidth=bw)
    assert labels.shape == (N_SAMPLES,)
    assert centers.shape == (labels.max() + 1, Xp.shape[1])
    assert 2 <= len(centers) <= N_SAMPLES // 2
    assert homogeneity_score(y, labels) > 0.2

def test_mnist_raw_pixels_runs(mnist_subset):
    X, _ = mnist_subset
    X = X[:60]
    bw = 0.15 * estimate_bandwidth(X, quantile=0.01, random_state=0)
    centers, labels = mean_shift(X, bandwidth=bw, max_iter=30)
    assert centers.shape[1] == 784
    assert len(labels) == 60
    assert np.isfinite(centers).all()