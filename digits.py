"""64D Digits Mean-Shift analysis comparing kernels across bandwidths."""

import time
from collections.abc import Callable

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_digits
from sklearn.metrics import adjusted_rand_score

from meanshift import flat_kernel, gaussian_kernel, mean_shift


def evaluate_kernel_sweep(
    X: np.ndarray,
    y_true: np.ndarray,
    kernel_name: str,
    kernel_fn: Callable[[np.ndarray, float], np.ndarray],
    bw_values: np.ndarray,
) -> list[dict]:
    """Run Mean-Shift across a grid of bandwidths and log progress."""
    sweep_results = []
    print(f"\nRunning {kernel_name} kernel sweep ({len(bw_values)} bandwidths)...")

    for bw in bw_values:
        bw_float = float(bw)
        t0 = time.perf_counter()
        centers, labels = mean_shift(X, bandwidth=bw_float, kernel=kernel_fn)
        elapsed = time.perf_counter() - t0
        ari = float(adjusted_rand_score(y_true, labels))

        print(
            f"  {kernel_name:<8} | BW={bw_float:5.1f} | "
            f"clusters={len(centers):>4} | ARI={ari:.3f} | {elapsed:.2f}s"
        )
        sweep_results.append(
            {
                "bandwidth": bw_float,
                "centers": centers,
                "labels": labels,
                "n_clusters": len(centers),
                "ari": ari,
                "time": elapsed,
            }
        )

    return sweep_results


def plot_centroid_digits(
    fig: plt.Figure,
    subplot_spec: plt.SubplotSpec,
    best_res: dict,
    y_true: np.ndarray,
    best_name: str,
) -> None:
    """Render top discovered 8x8 centroid prototypes with a dedicated header row."""
    centers = best_res["centers"]
    labels = best_res["labels"]

    cluster_sizes = [(c_id, int(np.sum(labels == c_id))) for c_id in range(len(centers))]
    cluster_sizes.sort(key=lambda item: item[1], reverse=True)
    top_clusters = cluster_sizes[:12]

    cols = 4
    rows = 3
    sub_gs = subplot_spec.subgridspec(
        rows + 1,
        cols,
        height_ratios=[0.28, 1.0, 1.0, 1.0],
        wspace=0.25,
        hspace=0.45,
    )

    # Dedicated header row so the section title never overlaps subplot titles
    header_ax = fig.add_subplot(sub_gs[0, :])
    header_ax.axis("off")
    header_ax.text(
        0.5,
        0.5,
        f"1. Discovered 8x8 Centroid Prototypes ({best_name}, "
        f"BW={best_res['bandwidth']:.1f})\n"
        f"Top {len(top_clusters)} of {best_res['n_clusters']} clusters "
        f"(label = dominant digit)",
        ha="center",
        va="center",
        fontsize=10.5,
    )

    for idx in range(rows * cols):
        row_idx = (idx // cols) + 1
        col_idx = idx % cols
        ax = fig.add_subplot(sub_gs[row_idx, col_idx])
        ax.axis("off")
        if idx < len(top_clusters):
            c_id, count = top_clusters[idx]
            mask = labels == c_id
            majority_digit = int(np.bincount(y_true[mask]).argmax())
            ax.imshow(centers[c_id].reshape(8, 8), cmap="gray_r")
            ax.set_title(
                f"C{c_id}: '{majority_digit}' (n={count})",
                fontsize=8.5,
                pad=3,
            )


def plot_confusion_heatmap(
    ax: plt.Axes,
    y_true: np.ndarray,
    labels: np.ndarray,
    n_clusters: int,
    ari: float,
) -> None:
    """Plot contingency matrix mapping true digits (0-9) to detected clusters."""
    cluster_order = np.argsort(
        [-int(np.sum(labels == c_id)) for c_id in range(n_clusters)]
    )[:15]

    matrix = np.zeros((10, len(cluster_order)), dtype=int)
    for col_idx, c_id in enumerate(cluster_order):
        mask = labels == c_id
        for digit in range(10):
            matrix[digit, col_idx] = int(np.sum(y_true[mask] == digit))

    im = ax.imshow(matrix, cmap="Blues", aspect="auto")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="Sample count")

    for r in range(10):
        for c in range(len(cluster_order)):
            val = matrix[r, c]
            if val > 0:
                text_color = "white" if val > matrix.max() * 0.55 else "black"
                ax.text(
                    c,
                    r,
                    str(val),
                    ha="center",
                    va="center",
                    color=text_color,
                    fontsize=7.5,
                )

    ax.set_yticks(range(10))
    ax.set_yticklabels([str(d) for d in range(10)], fontsize=9)
    ax.set_xticks(range(len(cluster_order)))
    ax.set_xticklabels([f"C{c}" for c in cluster_order], fontsize=8, rotation=30)
    ax.set_ylabel("True Digit (0-9)", fontsize=10)
    ax.set_xlabel("Detected Cluster ID", fontsize=10)
    ax.set_title(
        f"2. True Digit vs. Detected Cluster Matrix\n(ARI = {ari:.3f})",
        fontsize=10.5,
        pad=10,
    )


def main() -> None:
    """Run bandwidth and kernel comparison on 64D Digits and plot summary."""
    digits = load_digits()
    X = digits.data
    y_true = digits.target

    # Range 5..35 captures the optimal peak for both Gaussian (~7-9) and Flat (~25)
    bw_values = np.linspace(5.0, 35.0, 16)
    gaussian_sweep = evaluate_kernel_sweep(
        X, y_true, "Gaussian", gaussian_kernel, bw_values
    )
    flat_sweep = evaluate_kernel_sweep(X, y_true, "Flat", flat_kernel, bw_values)

    best_gauss = max(gaussian_sweep, key=lambda r: r["ari"])
    best_flat = max(flat_sweep, key=lambda r: r["ari"])

    if best_gauss["ari"] >= best_flat["ari"]:
        best_overall, best_name = best_gauss, "Gaussian"
    else:
        best_overall, best_name = best_flat, "Flat"

    print(
        f"\nBest overall: {best_name} | BW={best_overall['bandwidth']:.1f} | "
        f"Clusters={best_overall['n_clusters']} | ARI={best_overall['ari']:.3f}\n"
    )

    fig = plt.figure(figsize=(15.5, 10.5), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.08, h_pad=0.08, hspace=0.08, wspace=0.06)
    gs = fig.add_gridspec(2, 2)

    # Panel 1 (Top-Left): Reconstructed 8x8 centroid images
    plot_centroid_digits(fig, gs[0, 0], best_overall, y_true, best_name)

    # Panel 2 (Top-Right): True digit vs cluster contingency matrix
    ax2 = fig.add_subplot(gs[0, 1])
    plot_confusion_heatmap(
        ax2,
        y_true,
        best_overall["labels"],
        best_overall["n_clusters"],
        best_overall["ari"],
    )

    # Panel 3 (Bottom-Left): ARI vs Bandwidth
    ax3 = fig.add_subplot(gs[1, 0])
    gauss_aris = [r["ari"] for r in gaussian_sweep]
    flat_aris = [r["ari"] for r in flat_sweep]

    ax3.plot(
        bw_values,
        gauss_aris,
        "o-",
        color="tab:blue",
        linewidth=2,
        markersize=5,
        label="Gaussian Kernel",
    )
    ax3.plot(
        bw_values,
        flat_aris,
        "s--",
        color="tab:orange",
        linewidth=2,
        markersize=5,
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
        f"Max Gauss: {best_gauss['ari']:.2f}\n(BW={best_gauss['bandwidth']:.1f})",
        xy=(best_gauss["bandwidth"], best_gauss["ari"]),
        xytext=(10, 6),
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
        f"Max Flat: {best_flat['ari']:.2f}\n(BW={best_flat['bandwidth']:.1f})",
        xy=(best_flat["bandwidth"], best_flat["ari"]),
        xytext=(10, -8),
        textcoords="offset points",
        fontsize=8,
        color="tab:orange",
        fontweight="bold",
    )

    ax3.set_title("3. Clustering Quality (ARI) vs. Bandwidth", fontsize=10.5, pad=10)
    ax3.set_xlabel("Bandwidth (64D Euclidean scale)", fontsize=10)
    ax3.set_ylabel("Adjusted Rand Index (ARI)", fontsize=10)
    ax3.set_ylim(-0.03, 0.90)
    ax3.grid(True, linestyle=":", alpha=0.6)
    ax3.legend(loc="upper right", fontsize=9, framealpha=0.9)

    # Panel 4 (Bottom-Right): Detected Cluster Count vs Bandwidth
    ax4 = fig.add_subplot(gs[1, 1])
    gauss_counts = [r["n_clusters"] for r in gaussian_sweep]
    flat_counts = [r["n_clusters"] for r in flat_sweep]

    ax4.plot(
        bw_values,
        gauss_counts,
        "o-",
        color="tab:blue",
        linewidth=2,
        markersize=5,
        label="Gaussian Kernel",
    )
    ax4.plot(
        bw_values,
        flat_counts,
        "s--",
        color="tab:orange",
        linewidth=2,
        markersize=5,
        label="Flat Kernel",
    )
    ax4.axhline(
        10,
        color="green",
        linestyle=":",
        linewidth=1.8,
        label="True number of digits (10)",
    )
    ax4.set_title(
        "4. Detected Cluster Count vs. Bandwidth (zoomed 0-60)",
        fontsize=10.5,
        pad=10,
    )
    ax4.set_xlabel("Bandwidth (64D Euclidean scale)", fontsize=10)
    ax4.set_ylabel("Number of Detected Clusters", fontsize=10)
    ax4.set_ylim(0, 60)
    ax4.grid(True, linestyle=":", alpha=0.6)
    ax4.legend(loc="upper right", fontsize=9, framealpha=0.9)

    fig.suptitle(
        "Digits Dataset (64D) — Mean-Shift Kernel & Bandwidth Analysis",
        fontsize=14,
        fontweight="bold",
    )
    plt.show()


if __name__ == "__main__":
    main()