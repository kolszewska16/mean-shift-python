"""Invalid parameters and invalid input data."""

import numpy as np
import pytest

from meanshift import mean_shift

not_validated = pytest.mark.xfail(
    reason="mean_shift() nie waliduje jeszcze wejścia", strict=False
)
X_OK = np.array([[0.0, 0.0], [1.0, 1.0]])

@not_validated
@pytest.mark.parametrize("bw", [0, -1])
def test_invalid_bandwidth(bw):
    with pytest.raises(ValueError):
        mean_shift(X_OK, bandwidth=bw)

@not_validated
def test_invalid_kernel():
    # kernel jest teraz funkcją, nie napisem – napis powinien być odrzucony
    with pytest.raises(ValueError):
        mean_shift(X_OK, bandwidth=1.0, kernel="nope")

@not_validated
@pytest.mark.parametrize("bad", [[], [1, 2, 3], np.zeros((0, 2))])
def test_invalid_input_shape(bad):
    with pytest.raises(ValueError):
        mean_shift(bad, bandwidth=1.0)

@not_validated
@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
def test_non_finite_values_raise(bad_value):
    X = np.array([[0.0, 0.0], [1.0, bad_value]])
    with pytest.raises(ValueError):
        mean_shift(X, bandwidth=1.0)