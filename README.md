# mean-shift-python

A from-scratch implementation of the mean-shift clustering algorithm in Python, wuth unit-test suit and self-made 2D data generator.

Mean-shift groups points without knowing the number of clusters in advance. It finds the dense regions of the data (the modes of the underlying distribution) and assigns every point to the nearest one.

### How it works

1. Every point is moved step by step towars higher density: in each step is replaced by the kernel-weighted mean of the points around it (this is the "mean shift").
2. The process repeats untill the shift is smaller that `tol` (or `max_iter` is reached).
3. Points that end up at (almost) the same place, closer than `merge_tol`, form one cluster.

The only parameter that really matters is `bandwidth`, the radius of the neighbourhood: a small value gives many small clusters, a large one merges everything into one.

---

## Quick start

```bash
git clone https://github.com/kolszewska16/mean-shift-python.git
cd mean-shift-python

python -m venv venv 
source venv/bin/activate            # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

---

## Running the tests

Run everything from the repository root (where `pytest.ini` lives):

```bash
pytest                  # everything
pytest tests/basic      # basic tests only
pytest tests/advanced   # advanced tests only
ruff check .            # lint
```

If the `pytest` command is not found (for example outside the virtual environment), run it as a module instead. It does the same thing and is more robust to `PATH` problems:

```bash
python -m pytest
python -m pytest tests/basic
```

Selecting tests:

```bash
pytest tests/basic/test_kernels.py                          # one file
pytest tests/basic/test_kernels.py::test_kernels_values     # one test
```

### Useful flags

| Flag | Effect |
| --- | --- |
|`-v`| verbose: one line per test with result |
|`-q`| quiet: compact output (as in CI) |
|`-x`| stop at the first failure |
|`--lf`| run only the tests that failed last time |
|`-rs`| show the reasons why tests were skipped (e.g. Iris without scikit-learn) |

### Linting locally

CI runs [ruff](https://docs.astral.sh/ruff/); run the same check before pushing:

```bash
ruff check .            # report problems
ruff check . --fix      # also auto-fix what is safe (e.g. import order)
```

The **basic** tests cover the building blocks (kernels, one shift step, the core `fit` behaviour, output format, input validation, the data generator). The **advanced** tests check `predict`, the effect of parameters, invariants (translation, scaling, row order), clustering quality on generated data, and the real-world **Iris** dataset.

Iris is a useful reality check: setosa is perfectly separated, while versicolor and virginica overlap, so mean-shift finds **2 clusters, not 3 species**. That is a property of the data, not a bug. The Iris tests need `scikit-learn` and are skipped if it is missing; scikit-learn is used only to load the data and as a reference, not in the algorithm itself.

---

## Continuous integration

The GitHub Actions workflow run on every push and pull request, with one run per branch at a time (a newer run cancels the older one):
- **Lint** with `ruff`
- **Basic tests** and **Advanced tests** as separate jobs on Python 3.10, 3.11 and 3.12

The test jobs run only when the repository variable `RUN_TESTS` is set to `true` (Settings → Secrets and variables → Actions → Variables)