"""
Parallel coordinates plot of a compression sweep (own matplotlib implementation,
same idea as the W&B / MLflow chart): one line per run, one vertical axis per
setting or result, each axis scaled to its own min..max, lines colored by accuracy.

Usage: python plot_parallel.py results/sweep_results.csv results/parallel_coordinates.png
"""
import csv
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DEFAULT_AXES = [
    ("weight_bits", "weight bits"),
    ("dw_bits", "depthwise bits"),
    ("first_last_bits", "first/last bits"),
    ("act_bits", "activation bits"),
    ("per_channel", "per-channel"),
    ("fold_bn", "BN folded"),
    ("compression_ratio", "model compression"),
    ("act_compression_ratio", "activation compression"),
    ("model_size_mb", "model size (MB)"),
    ("quantized_acc", "accuracy (%)"),
]


def _to_float(v):
    if v in ("True", "False"):
        return float(v == "True")
    return float(v)


def plot_parallel(rows, out_path, axes=DEFAULT_AXES, color_key="quantized_acc", title=None):
    keys = [k for k, _ in axes if k in rows[0]]
    labels = [lbl for k, lbl in axes if k in rows[0]]
    data = np.array([[_to_float(r[k]) for k in keys] for r in rows])
    lo, hi = data.min(0), data.max(0)
    span = np.where(hi > lo, hi - lo, 1.0)
    norm = (data - lo) / span
    norm[:, hi == lo] = 0.5

    color_vals = np.array([_to_float(r[color_key]) for r in rows])
    cmap = plt.get_cmap("viridis")
    cnorm = plt.Normalize(color_vals.min(), color_vals.max())

    fig, ax = plt.subplots(figsize=(1.45 * len(keys) + 2, 6))
    x = np.arange(len(keys))
    for i in np.argsort(color_vals):  # best runs drawn last (on top)
        ax.plot(x, norm[i], color=cmap(cnorm(color_vals[i])), alpha=0.85, lw=1.6)
    for j, k in enumerate(keys):
        ax.axvline(j, color="0.3", lw=0.8)
        uniq = np.unique(np.round(data[:, j], 1))  # merge near-identical values (e.g. 5.33 vs 5.328)
        ticks = uniq if len(uniq) <= 6 else np.linspace(lo[j], hi[j], 5)
        for t in ticks:
            y = 0.5 if hi[j] == lo[j] else (t - lo[j]) / span[j]
            txt = ("yes" if t == 1 else "no") if k in ("per_channel", "fold_bn") else f"{t:.4g}"
            ax.text(j - 0.04, y, txt, ha="right", va="center", fontsize=7, color="0.25")
    ax.set_xticks(x, labels, rotation=20, ha="right", fontsize=9)
    ax.set_yticks([])
    ax.set_xlim(-0.6, len(keys) - 0.6)
    ax.set_ylim(-0.05, 1.05)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=cnorm)
    fig.colorbar(sm, ax=ax, pad=0.01, fraction=0.03).set_label("accuracy (%)")
    ax.set_title(title or f"MobileNet-v2 / CIFAR-10 compression sweep ({len(rows)} runs)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else "results/sweep_results.csv"
    dst = sys.argv[2] if len(sys.argv) > 2 else "results/parallel_coordinates.png"
    with open(src) as f:
        plot_parallel(list(csv.DictReader(f)), dst)
    print(f"saved {dst}")
