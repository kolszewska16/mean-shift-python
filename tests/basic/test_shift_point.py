import numpy as np
import pytest

from meanshift import flat_kernel, gaussian_kernel, shift_point


def test_shift_point_moves_towards_density():
    X = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
    new = shift_point(np.array([0.5, 0.0]), X, 1.0, gaussian_kernel)
    assert new[0] > 0.5

def test_shift_point_flat_is_mean_of_neighbours():
    X = np.array([[0.0], [1.0], [10.0]])
    new = shift_point(np.array([0.0]), X, 2.0, flat_kernel)
    assert new[0] == pytest.approx(0.5)

def test_shift_point_symmetric_data_returns_center():
    X = np.array([[-1.0], [1.0]])
    assert shift_point(np.array([0.0]), X, 1.0, gaussian_kernel)[0] == pytest.approx(0.0)

def test_shift_point_single_point_is_fixed_point():
    X = np.array([[2.0, 3.0]])
    new = shift_point(np.array([2.0, 3.0]), X, 1.0, gaussian_kernel)
    assert new == pytest.approx([2.0, 3.0])

def test_shift_point_without_neighbours_stays_put():
    X = np.array([[100.0, 100.0]])
    x = np.array([0.0, 0.0])
    assert shift_point(x, X, 1.0, flat_kernel) == pytest.approx(x)

def test_shift_point_does_not_modify_inputs():
    X = np.array([[0.0], [1.0], [2.0]])
    x = np.array([0.5])
    X0, x0 = X.copy(), x.copy()
    shift_point(x, X, 1.0, gaussian_kernel)
    assert np.array_equal(X, X0) and np.array_equal(x, x0)