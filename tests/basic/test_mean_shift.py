import numpy as np
import pytest
from sklearn.metrics import adjusted_rand_score

from meanshift import flat_kernel, gaussian_kernel, mean_shift, shift_point


# kernels
def test_gaussian_zero_distance_is_one():
    assert gaussian_kernel(np.array([0.0]), 1.0)[0] == pytest.approx(1.0)

def test_gaussian_known_value():
    assert gaussian_kernel(np.array([1.0]), 1.0)[0] == pytest.approx(np.exp(-0.5))

def test_gaussian_monotonic_decreasing():
    w = gaussian_kernel(np.linspace(0, 10, 50), 1.5)
    assert np.all(np.diff(w) < 0)

def test_gaussian_accepts_list():
    w = gaussian_kernel([0.0, 1.0, 4.0], 1.0)
    assert isinstance(w, np.ndarray) and w.shape == (3,)

def test_gaussian_larger_bandwidth_larger_weights():
    d2 = np.array([4.0])
    assert gaussian_kernel(d2, 3.0)[0] > gaussian_kernel(d2, 1.0)[0]

def test_flat_boundary():
    d2 = np.array([0.0, 0.99, 1.0, 1.01, 9.0])
    np.testing.assert_array_equal(flat_kernel(d2, 1.0), [1, 1, 1, 0, 0])

def test_flat_returns_float():
    assert flat_kernel(np.array([0.0, 4.0]), 1.0).dtype == float

# shift_point
def test_shift_single_point_stays():
    X = np.array([[1.0, 2.0]])
    np.testing.assert_allclose(shift_point(X[0], X, 1.0), X[0])

def test_shift_flat_kernel_mean_of_neighbours():
    X = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [50.0, 50.0]])
    out = shift_point(np.array([0.0, 0.0]), X, 1.5, kernel=flat_kernel)
    np.testing.assert_allclose(out, X[:3].mean(axis=0))

def test_shift_zero_weight_returns_copy():
    X = np.array([[10.0, 10.0], [11.0, 10.0]])
    x = np.array([0.0, 0.0])
    out = shift_point(x, X, 1.0, kernel=flat_kernel)
    np.testing.assert_array_equal(out, x)
    assert out is not x

def test_shift_does_not_mutate_inputs():
    X = np.random.default_rng(0).normal(size=(20, 3))
    x = X[0].copy()
    X_before = X.copy()
    shift_point(x, X, 1.0)
    np.testing.assert_array_equal(X, X_before)
    np.testing.assert_array_equal(x, X[0])

def test_shift_towards_denser_side():
    X = np.array([[0.0, 0.0], [1.0, 0.0], [1.2, 0.0], [1.4, 0.0]])
    assert shift_point(np.array([0.0, 0.0]), X, 1.0)[0] > 0.0

def test_shift_result_within_data_bounds():
    X = np.random.default_rng(1).normal(size=(50, 2))
    out = shift_point(X[0], X, 0.8)
    assert np.all(out >= X.min(axis=0)) and np.all(out <= X.max(axis=0))

# mean_shift
@pytest.mark.parametrize("kernel", [gaussian_kernel, flat_kernel])
def test_two_blobs_two_clusters(two_blobs, kernel):
    X, y = two_blobs
    centers, labels = mean_shift(X, bandwidth=1.5, kernel=kernel)
    assert len(centers) == 2
    assert adjusted_rand_score(y, labels) == pytest.approx(1.0)

def test_centers_close_to_true_means(two_blobs):
    X, y = two_blobs
    centers, _ = mean_shift(X, bandwidth=1.5)
    for c in (0, 1):
        true_mean = X[y == c].mean(axis=0)
        assert np.min(np.linalg.norm(centers - true_mean, axis=1)) < 0.5

def test_output_shapes_and_label_range(two_blobs):
    X, _ = two_blobs
    centers, labels = mean_shift(X, bandwidth=1.5)
    assert labels.shape == (len(X),)
    assert centers.shape[1] == X.shape[1]
    assert set(labels) == set(range(len(centers)))

def test_huge_bandwidth_single_cluster(two_blobs):
    X, _ = two_blobs
    centers, labels = mean_shift(X, bandwidth=100.0)
    assert len(centers) == 1
    assert np.all(labels == 0)

def test_mean_shift_does_not_modify_input(two_blobs):
    X, _ = two_blobs
    X_before = X.copy()
    mean_shift(X, bandwidth=1.5)
    np.testing.assert_array_equal(X, X_before)

def test_single_point():
    centers, labels = mean_shift(np.array([[1.0, 2.0]]), bandwidth=1.0)
    assert centers.shape == (1, 2)
    np.testing.assert_array_equal(labels, [0])

def test_identical_points_single_cluster():
    centers, _labels = mean_shift(np.ones((10, 3)), bandwidth=1.0)
    assert len(centers) == 1
    np.testing.assert_allclose(centers[0], 1.0)

def test_deterministic(two_blobs):
    X, _ = two_blobs
    c1, l1 = mean_shift(X, bandwidth=1.5)
    c2, l2 = mean_shift(X, bandwidth=1.5)
    np.testing.assert_array_equal(l1, l2)
    np.testing.assert_allclose(c1, c2)

def test_small_merge_threshold_more_clusters(two_blobs):
    X, _ = two_blobs
    c_default, _ = mean_shift(X, bandwidth=1.5)
    c_tiny, _ = mean_shift(X, bandwidth=1.5, merge_threshold=1e-9, tol=1e-2, max_iter=3)
    assert len(c_tiny) >= len(c_default)

def test_max_iter_one_valid_result(two_blobs):
    X, _ = two_blobs
    centers, labels = mean_shift(X, bandwidth=1.5, max_iter=1)
    assert len(labels) == len(X) and len(centers) >= 1

# three blobs
def test_three_blobs_three_clusters(three_blobs):
    X, y = three_blobs
    centers, labels = mean_shift(X, bandwidth=1.5)
    assert len(centers) == 3
    assert adjusted_rand_score(y, labels) == pytest.approx(1.0)

def test_three_blobs_centers_close_to_true_means(three_blobs):
    X, y = three_blobs
    centers, _ = mean_shift(X, bandwidth=1.5)
    for c in range(3):
        true_mean = X[y == c].mean(axis=0)
        assert np.min(np.linalg.norm(centers - true_mean, axis=1)) < 0.5