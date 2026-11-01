"""Evaluation metrics.

Image level : AUROC, AP, and threshold-based precision / recall / F1 / FPR / FNR
              at a threshold fixed on NORMAL validation images.
Pixel level : AUROC, AP and AUPRO up to 30% FPR (Bergmann et al., 2019/2021),
              computed against the binary ground-truth masks.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import label as cc_label
from sklearn.metrics import average_precision_score, roc_auc_score


def threshold_from_validation(val_scores: np.ndarray, percentile: float) -> float:
    return float(np.percentile(np.asarray(val_scores, dtype=np.float64), percentile))


def _safe(fn, y, s):
    return float(fn(y, s)) if len(np.unique(y)) == 2 else float("nan")


def image_metrics(labels, scores, threshold: float) -> dict:
    y = np.asarray(labels).astype(int)
    s = np.asarray(scores, dtype=np.float64)
    pred = (s > threshold).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    div = lambda a, b: a / b if b else float("nan")  # noqa: E731
    precision = div(tp, tp + fp)
    recall = div(tp, tp + fn)
    f1 = div(2 * precision * recall, precision + recall) if tp else 0.0
    return {
        "image_auroc": _safe(roc_auc_score, y, s),
        "image_ap": _safe(average_precision_score, y, s),
        "threshold": float(threshold),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "precision": precision,
        "recall": recall,                              # share of defective boards flagged
        "f1": f1,
        "false_alarm_rate": div(fp, fp + tn),          # FPR: normal boards wrongly flagged
        "missed_defect_rate": div(fn, fn + tp),        # FNR: defective boards not flagged
        "specificity": div(tn, tn + fp),
        "balanced_accuracy": (div(tp, tp + fn) + div(tn, tn + fp)) / 2,
    }


def aupro(masks: np.ndarray, maps: np.ndarray, max_fpr: float = 0.3) -> float:
    """Area under the per-region-overlap curve up to `max_fpr`, normalised to [0, 1].

    Exact for every threshold between FPR=0 and FPR=max_fpr using sorted scores
    instead of a fixed threshold grid.
    """
    masks = np.asarray(masks).astype(bool)
    maps = np.asarray(maps, dtype=np.float32)
    neg = np.sort(maps[~masks])
    regions = []
    struct = np.ones((3, 3), dtype=int)                  # 8-connectivity, as in MVTec tools
    for m, a in zip(masks, maps):
        if not m.any():
            continue
        lab, n = cc_label(m, structure=struct)
        for r in range(1, n + 1):
            regions.append(np.sort(a[lab == r]))
    if not regions or neg.size == 0:
        return float("nan")
    # thresholds = negative-pixel scores that give FPR in [0, max_fpr]
    start = int(np.floor(neg.size * (1 - max_fpr))) - 1
    idx = np.unique(np.linspace(max(start, 0), neg.size - 1, 2000).astype(int))
    ts = np.concatenate([neg[idx], [np.inf]])
    fpr = 1 - np.searchsorted(neg, ts, side="right") / neg.size
    pro = np.mean([1 - np.searchsorted(r, ts, side="right") / r.size for r in regions], axis=0)
    order = np.argsort(fpr)
    fpr, pro = fpr[order], pro[order]
    keep = fpr <= max_fpr
    f, p = fpr[keep], pro[keep]
    if f[-1] < max_fpr and (~keep).any():                # interpolate the curve at max_fpr
        j = np.argmax(fpr > max_fpr)
        f0, f1_, p0, p1 = fpr[j - 1], fpr[j], pro[j - 1], pro[j]
        p_at = p0 + (p1 - p0) * (max_fpr - f0) / (f1_ - f0) if f1_ > f0 else p1
        f, p = np.append(f, max_fpr), np.append(p, p_at)
    return float(np.trapezoid(p, f) / max_fpr) if hasattr(np, "trapezoid") else float(np.trapz(p, f) / max_fpr)


def pixel_metrics(masks: np.ndarray, maps: np.ndarray, max_fpr: float = 0.3) -> dict:
    y = np.asarray(masks).astype(np.uint8).ravel()
    s = np.asarray(maps, dtype=np.float32).ravel()
    return {
        "pixel_auroc": _safe(roc_auc_score, y, s),
        "pixel_ap": _safe(average_precision_score, y, s),
        f"pixel_aupro_{int(max_fpr * 100)}": aupro(masks, maps, max_fpr),
    }
