import matplotlib.pyplot as plt
import numpy as np

from data_generator import make_blobs_2d
from meanshift import gaussian_kernel, mean_shift


def generate_separated_centers(
    rng: np.random.Generator,
    n_clusters: int,
    low: float = 0.0,
    high: float = 8.5,
    min_dist: float = 2.8,
    max_attempts: int = 1000,
) -> np.ndarray:
    """Sample cluster centers while enforcing a minimum Euclidean distance between them."""
    centers = []
    attempts = 0

    while len(centers) < n_clusters and attempts < max_attempts:
        attempts += 1
        candidate = rng.uniform(low, high, size=2)

        if not centers or all(np.linalg.norm(candidate - c) >= min_dist for c in centers):
            centers.append(candidate)

    if len(centers) < n_clusters:
        raise RuntimeError(
            f"Could not sample {n_clusters} centers with min_dist={min_dist} within {max_attempts} attempts."
        )

    return np.array(centers)


def main():
    # 1. Pseudorandom cluster centers separated by at least min_dist
    rng = np.random.default_rng()
    n_true_clusters = 4
    true_centers = generate_separated_centers(
        rng, n_clusters=n_true_clusters, low=0.0, high=8.5, min_dist=2.8
    )

    # 2. High spread (std=1.3) creates overlapping cluster boundaries
    X, _ = make_blobs_2d(true_centers, n_per_blob=80, std=1.3, seed=None)

    # 3. Compare two different bandwidth values side by side
    bandwidths = [1.1, 2.3]
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharex=True, sharey=True)

    for ax, bw in zip(axes, bandwidths):
        centers, labels = mean_shift(X, bandwidth=bw, kernel=gaussian_kernel)

        ax.scatter(
            X[:, 0],
            X[:, 1],
            c=labels,
            cmap="tab20",
            alpha=0.75,
            edgecolors="k",
            linewidths=0.4,
            label="Data points",
        )

        ax.scatter(
            true_centers[:, 0],
            true_centers[:, 1],
            c="white",
            marker="^",
            s=130,
            edgecolors="black",
            linewidths=1.2,
            zorder=4,
            label="True centers",
        )

        ax.scatter(
            centers[:, 0],
            centers[:, 1],
            c="red",
            marker="X",
            s=190,
            edgecolors="black",
            zorder=5,
            label="Mean-Shift centroids",
        )

        for center in centers:
            circle = plt.Circle(
                (center[0], center[1]),
                bw,
                color="red",
                fill=False,
                linestyle="--",
                alpha=0.45,
            )
            ax.add_patch(circle)

        ax.set_title(
            f"bandwidth = {bw} | detected clusters: {len(centers)} (true: {n_true_clusters})"
        )
        ax.set_xlabel("Feature X1")
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(loc="upper right", fontsize=8)

    axes[0].set_ylabel("Feature X2")
    fig.suptitle("2D Mean-Shift Comparison on Overlapping Clusters", fontsize=13)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()