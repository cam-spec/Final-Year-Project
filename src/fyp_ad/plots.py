"""Figures for the report: example heatmaps, score distributions, ROC / PR curves."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402


def heatmap_grid(images, masks, maps, titles, out: Path, floor: float, threshold: float):
    n = len(images)
    if n == 0:
        return
    fig, axes = plt.subplots(n, 3, figsize=(9, 3 * n), squeeze=False)
    for i in range(n):
        disp = np.clip((maps[i] - floor) / max(threshold - floor, 1e-8), 0, 1)
        axes[i, 0].imshow(images[i]); axes[i, 0].set_title(titles[i], fontsize=8)
        axes[i, 1].imshow(masks[i], cmap="gray", vmin=0, vmax=1); axes[i, 1].set_title("ground truth", fontsize=8)
        axes[i, 2].imshow(images[i]); axes[i, 2].imshow(disp, cmap="jet", alpha=0.45, vmin=0, vmax=1)
        axes[i, 2].set_title("anomaly map (red = threshold level)", fontsize=8)
        for a in axes[i]:
            a.axis("off")
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def score_histogram(labels, scores, threshold, out: Path, title: str):
    labels, scores = np.asarray(labels), np.asarray(scores)
    fig, ax = plt.subplots(figsize=(6, 3.5))
    bins = np.linspace(scores.min(), scores.max(), 40)
    ax.hist(scores[labels == 0], bins=bins, alpha=0.6, label="normal (test)")
    ax.hist(scores[labels == 1], bins=bins, alpha=0.6, label="defective (test)")
    ax.axvline(threshold, color="k", ls="--", label="threshold (val p95)")
    ax.set_xlabel("image anomaly score"); ax.set_ylabel("images"); ax.set_title(title)
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out, dpi=110); plt.close(fig)


def roc_pr_curves(labels, scores, out: Path, title: str):
    if len(np.unique(labels)) < 2:
        return
    fpr, tpr, _ = roc_curve(labels, scores)
    p, r, _ = precision_recall_curve(labels, scores)
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.8))
    a.plot(fpr, tpr); a.plot([0, 1], [0, 1], "k:", lw=0.8)
    a.set_xlabel("false alarm rate"); a.set_ylabel("recall"); a.set_title("ROC")
    b.plot(r, p); b.set_xlabel("recall"); b.set_ylabel("precision"); b.set_title("Precision-recall")
    fig.suptitle(title); fig.tight_layout(); fig.savefig(out, dpi=110); plt.close(fig)
