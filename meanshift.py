import numpy as np


def gaussian_kernel(d2: np.ndarray, bandwidth: float) -> np.ndarray:
    """Compute Gaussian kernel weights for squared Euclidean distances d2."""
    d2 = np.asarray(d2, dtype=float)
    return np.exp(-d2 / (2.0 * (bandwidth ** 2)))


def flat_kernel(d2: np.ndarray, bandwidth: float) -> np.ndarray:
    """Return 1.0 for points within bandwidth (d2 <= bandwidth^2), and 0.0 otherwise."""
    d2 = np.asarray(d2, dtype=float)
    return (d2 <= bandwidth ** 2).astype(float)


def shift_point(
    x: np.ndarray,
    X: np.ndarray,
    bandwidth: float,
    kernel=gaussian_kernel,
) -> np.ndarray:
    """Perform a single mean-shift step for point x toward higher density in X."""
    x_arr = np.asarray(x, dtype=float)
    X_arr = np.asarray(X, dtype=float)

    d2 = np.sum((X_arr - x_arr) ** 2, axis=1)
    weights = kernel(d2, bandwidth)
    total_weight = np.sum(weights)

    if total_weight == 0.0:
        return x_arr.copy()

    return np.sum(weights[:, np.newaxis] * X_arr, axis=0) / total_weight


def mean_shift(
    X: np.ndarray,
    bandwidth: float,
    kernel=gaussian_kernel,
    tol: float = 1e-4,
    max_iter: int = 300,
    merge_threshold: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Run full Mean-Shift clustering on dataset X (e.g., 2D points)."""
    X_arr = np.asarray(X, dtype=float)
    if merge_threshold is None:
        merge_threshold = bandwidth / 2.0

    shifted = X_arr.copy()
    for i in range(len(X_arr)):
        point = shifted[i]
        for _ in range(max_iter):
            new_point = shift_point(point, X_arr, bandwidth, kernel=kernel)
            if np.linalg.norm(new_point - point) < tol:
                point = new_point
                break
            point = new_point
        shifted[i] = point

    centers: list[np.ndarray] = []
    labels = np.zeros(len(X_arr), dtype=int)

    for i, pt in enumerate(shifted):
        assigned = False
        for c_idx, center in enumerate(centers):
            if np.linalg.norm(pt - center) <= merge_threshold:
                labels[i] = c_idx
                centers[c_idx] = 0.5 * (centers[c_idx] + pt)
                assigned = True
                break
        if not assigned:
            centers.append(pt)
            labels[i] = len(centers) - 1

    return np.array(centers), labels