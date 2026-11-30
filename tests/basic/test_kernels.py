import numpy as np
import pytest

from meanshift import flat_kernel, gaussian_kernel


def test_kernel_values():
    assert gaussian_kernel(np.array([0.0]), 1.0)[0] == pytest.approx(1.0)
    assert gaussian_kernel(np.array([1.0]), 1.0)[0] == pytest.approx(np.exp(-0.5))
    assert list(flat_kernel(np.array([0.5, 1.0, 1.5]), 1.0)) == [1.0, 1.0, 0.0]

def test_gaussian_kernel_decreases_with_distance():
    d2 = np.array([0.0, 0.5, 1.0, 4.0, 9.0])
    w = gaussian_kernel(d2, 1.0)
    assert np.all(np.diff(w) < 0)
    assert np.all(w > 0)

def test_gaussian_kernel_wider_bandwidth_gives_larger_weights():
    d2 = np.array([4.0])
    assert gaussian_kernel(d2, 2.0)[0] > gaussian_kernel(d2, 1.0)[0]

def test_flat_kernel_is_zero_or_one_and_inclusive():
    w = flat_kernel(np.array([0.0, 0.99, 1.0, 1.01]), 1.0)
    assert set(w.tolist()) <= {0.0, 1.0}
    assert w.tolist() == [1.0, 1.0, 1.0, 0.0]