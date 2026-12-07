"""2D Iris Mean-Shift analysis comparing Gaussian and Flat kernels across bandwidths."""

from collections.abc import Callable

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_iris
from sklearn.metrics import adjusted_rand_score

from meanshift import flat_kernel, gaussian_kernel, mean_shift


def evaluate_kernel_sweep(
    X: np.ndarray,
    y_true: np.ndarray,
    kernel_fn: Callable[[np.ndarray, float], np.ndarray],
    bw_values: np.ndarray,
) -> list[dict]:
    """Run Mean-Shift across a grid of bandwidths for a single kernel."""
    sweep_results = []
    for bw in bw_values:
        bw_float = float(bw)
        centers, labels = mean_shift(X, bandwidth=bw_float, kernel=kernel_fn)
        ari = float(adjusted_rand_score(y_true, labels))
        sweep_results.append(
            {
                "bandwidth": bw_float,
                "centers": centers,
                "labels": labels,
                "n_clusters": len(centers),
                "ari": ari,
            }
        )
    return sweep_results


def print_sweep_summary(
    gaussian_sweep: list[dict],
    flat_sweep: list[dict],
) -> tuple[dict, dict]:
    """Print best scores and bandwidth sweep table to the console."""
    best_gauss = max(gaussian_sweep, key=lambda r: r["ari"])
    best_flat = max(flat_sweep, key=lambda r: r["ari"])

    print("\n=== Iris 2D Kernel & Bandwidth Sweep Summary ===")
    print(
        f"Best Gaussian -> BW = {best_gauss['bandwidth']:.2f} | "
        f"Clusters = {best_gauss['n_clusters']} | ARI = {best_gauss['ari']:.3f}"
    )
    print(
        f"Best Flat     -> BW = {best_flat['bandwidth']:.2f} | "
        f"Clusters = {best_flat['n_clusters']} | ARI = {best_flat['ari']:.3f}"
    )
    print("-" * 62)
    print(
        f"{'BW':>5} | {'Gauss Clust':>11} | {'Gauss ARI':>9} | "
        f"{'Flat Clust':>10} | {'Flat ARI':>8}"
    )
    print("-" * 62)

    for g_res, f_res in zip(gaussian_sweep[::2], flat_sweep[::2]):
        print(
            f"{g_res['bandwidth']:>5.2f} | {g_res['n_clusters']:>11} | "
            f"{g_res['ari']:>9.3f} | {f_res['n_clusters']:>10} | "
            f"{f_res['ari']:>8.3f}"
        )
    print("=" * 62 + "\n")

    return best_gauss, best_flat


def plot_best_kernel_fit(
    ax: plt.Axes,
    X_2d: np.ndarray,
    y_true: np.ndarray,
    target_names: np.ndarray,
    best_res: dict,
    title_prefix: str,
    x_label: str,
    y_label: str,
) -> None:
    """Plot 2D clustering result with marker shapes encoding true species."""
    bw = best_res["bandwidth"]
    centers = best_res["centers"]
    labels = best_res["labels"]

    markers = ["o", "^", "s"]
    cmap = plt.get_cmap("tab10")

    for t_id, (name, marker) in enumerate(zip(target_names, markers)):
        mask = y_true == t_id
        point_colors = [cmap(int(lbl) % 10) for lbl in labels[mask]]
        ax.scatter(
            X_2d[mask, 0],
            X_2d[mask, 1],
            c=point_colors,
            marker=marker,
            s=46,
            alpha=0.85,
            edgecolors="black",
            linewidths=0.45,
            label=f"True: {name.capitalize()}",
        )

    ax.scatter(
        centers[:, 0],
        centers[:, 1],
        c="red",
        marker="X",
        s=175,
        edgecolors="black",
        zorder=5,
        label="Centroids",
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
        f"{title_prefix} (BW = {bw:.2f})\n"
        f"Clusters: {best_res['n_clusters']} (true: 3) | ARI = {best_res['ari']:.3f}",
        fontsize=10.5,
        pad=10,
    )
    ax.set_xlabel(x_label, fontsize=10)
    ax.set_ylabel(y_label, fontsize=10)
    ax.set_xlim(0.2, 7.6)
    ax.set_ylim(-0.6, 3.2)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper left", fontsize=8, framealpha=0.9)


def main() -> None:
    """Compare Gaussian and Flat kernels across bandwidths on 2D Iris data."""
    iris = load_iris()
    X_2d = iris.data[:, [2, 3]]
    y_true = iris.target
    x_label = "Petal length (cm)"
    y_label = "Petal width (cm)"

    # Range 0.05..1.50 (step 0.05): from single-point micro-clusters up to collapse
    bw_values = np.linspace(0.05, 1.50, 30)
    gaussian_sweep = evaluate_kernel_sweep(X_2d, y_true, gaussian_kernel, bw_values)
    flat_sweep = evaluate_kernel_sweep(X_2d, y_true, flat_kernel, bw_values)
    best_gauss, best_flat = print_sweep_summary(gaussian_sweep, flat_sweep)

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.5), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.08, h_pad=0.08, hspace=0.08, wspace=0.06)

    # Panel 1 (Top-Left): Best Gaussian Kernel Fit
    plot_best_kernel_fit(
        axes[0, 0],
        X_2d,
        y_true,
        iris.target_names,
        best_gauss,
        "1. Best Gaussian Kernel Fit",
        x_label,
        y_label,
    )

    # Panel 2 (Top-Right): Best Flat Kernel Fit
    plot_best_kernel_fit(
        axes[0, 1],
        X_2d,
        y_true,
        iris.target_names,
        best_flat,
        "2. Best Flat Kernel Fit",
        x_label,
        y_label,
    )

    # Panel 3 (Bottom-Left): Clustering Quality (ARI) vs Bandwidth
    ax3 = axes[1, 0]
    gauss_aris = [r["ari"] for r in gaussian_sweep]
    flat_aris = [r["ari"] for r in flat_sweep]

    ax3.plot(
        bw_values,
        gauss_aris,
        "o-",
        color="tab:blue",
        linewidth=2,
        markersize=4.5,
        label="Gaussian Kernel",
    )
    ax3.plot(
        bw_values,
        flat_aris,
        "s--",
        color="tab:orange",
        linewidth=2,
        markersize=4.5,
        label="Flat Kernel",
    )
    ax3.scatter(
        [best_gauss["bandwidth"]],
        [best_gauss["ari"]],
        color="tab:blue",
        s=110,
        zorder=5,
        edgecolors="black",
    )
    ax3.annotate(
        f"Max Gauss: {best_gauss['ari']:.2f}\n(BW={best_gauss['bandwidth']:.2f})",
        xy=(best_gauss["bandwidth"], best_gauss["ari"]),
        xytext=(-42, 10),
        textcoords="offset points",
        fontsize=8,
        color="tab:blue",
        fontweight="bold",
    )
    ax3.scatter(
        [best_flat["bandwidth"]],
        [best_flat["ari"]],
        color="tab:orange",
        s=110,
        zorder=5,
        edgecolors="black",
    )
    ax3.annotate(
        f"Max Flat: {best_flat['ari']:.2f}\n(BW={best_flat['bandwidth']:.2f})",
        xy=(best_flat["bandwidth"], best_flat["ari"]),
        xytext=(10, 6),
        textcoords="offset points",
        fontsize=8,
        color="tab:orange",
        fontweight="bold",
    )

    ax3.set_title("3. Clustering Quality (ARI) vs. Bandwidth", fontsize=10.5, pad=10)
    ax3.set_xlabel("Bandwidth (cm)", fontsize=10)
    ax3.set_ylabel("Adjusted Rand Index (ARI)", fontsize=10)
    ax3.set_xlim(0.0, 1.55)
    ax3.set_ylim(-0.04, 1.08)
    ax3.grid(True, linestyle=":", alpha=0.6)
    ax3.legend(loc="lower right", fontsize=9, framealpha=0.9)

    # Panel 4 (Bottom-Right): Detected Cluster Count vs Bandwidth
    ax4 = axes[1, 1]
    gauss_counts = [r["n_clusters"] for r in gaussian_sweep]
    flat_counts = [r["n_clusters"] for r in flat_sweep]
    max_y = max(max(gauss_counts), max(flat_counts)) + 8

    ax4.plot(
        bw_values,
        gauss_counts,
        "o-",
        color="tab:blue",
        linewidth=2,
        markersize=4.5,
        label="Gaussian Kernel",
    )
    ax4.plot(
        bw_values,
        flat_counts,
        "s--",
        color="tab:orange",
        linewidth=2,
        markersize=4.5,
        label="Flat Kernel",
    )
    ax4.axhline(
        3,
        color="green",
        linestyle=":",
        linewidth=1.8,
        label="True number of species (3)",
    )
    ax4.set_title("4. Detected Cluster Count vs. Bandwidth", fontsize=10.5, pad=10)
    ax4.set_xlabel("Bandwidth (cm)", fontsize=10)
    ax4.set_ylabel("Number of Detected Clusters", fontsize=10)
    ax4.set_xlim(0.0, 1.55)
    ax4.set_ylim(0, max_y)
    ax4.grid(True, linestyle=":", alpha=0.6)
    ax4.legend(loc="upper right", fontsize=9, framealpha=0.9)

    fig.suptitle(
        "Iris Dataset (2D) — Gaussian vs. Flat Kernel Comparison",
        fontsize=14,
        fontweight="bold",
    )
    plt.show()


if __name__ == "__main__":
    main()