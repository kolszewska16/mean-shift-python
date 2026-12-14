import pytest
from sklearn.datasets import load_iris
from sklearn.metrics import adjusted_rand_score

from meanshift import flat_kernel, mean_shift


@pytest.fixture(scope="module")
def iris_data():
    iris = load_iris()
    return iris.data, iris.target

def test_iris_cluster_count_reasonable(iris_data):
    X, _ = iris_data
    centers, labels = mean_shift(X, bandwidth=1.0)
    assert 2 <= len(centers) <= 4
    assert labels.shape == (150,)
    assert centers.shape[1] == 4

def test_iris_setosa_separated(iris_data):
    X, y = iris_data
    _, labels = mean_shift(X, bandwidth=1.0)
    setosa_labels = set(labels[y == 0])
    other_labels = set(labels[y != 0])
    assert len(setosa_labels) == 1
    assert setosa_labels.isdisjoint(other_labels)

def test_iris_agreement_with_species(iris_data):
    X, y = iris_data
    _, labels = mean_shift(X, bandwidth=1.0)
    assert adjusted_rand_score(y, labels) > 0.5

def test_iris_flat_kernel_also_separates_setosa(iris_data):
    X, y = iris_data
    _, labels = mean_shift(X, bandwidth=1.0, kernel=flat_kernel)
    assert set(labels[y == 0]).isdisjoint(set(labels[y != 0]))