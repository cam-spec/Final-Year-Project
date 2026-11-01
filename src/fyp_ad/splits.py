"""Reproducible train / validation / test allocation.

* Test set = the official VisA 1cls test rows, untouched.
* Validation = a seeded random `val_fraction` of each category's NORMAL training pool.
* Train = the remaining normal training images.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def make_splits(official: pd.DataFrame, categories: list[str], val_fraction: float, seed: int):
    out: dict[str, dict[str, pd.DataFrame]] = {}
    for cat in categories:
        sub = official[official["object"] == cat]
        if sub.empty:
            raise ValueError(f"Category {cat!r} not found in split CSV")
        pool = sub[(sub["split"] == "train")]
        if pool["is_anomaly"].any():
            raise ValueError(f"{cat}: official training pool contains anomalous images")
        test = sub[sub["split"] == "test"]
        rng = np.random.default_rng(seed)
        idx = rng.permutation(len(pool))
        n_val = int(round(len(pool) * val_fraction))
        val = pool.iloc[np.sort(idx[:n_val])]
        train = pool.iloc[np.sort(idx[n_val:])]
        out[cat] = {"train": train, "val": val, "test": test}
    return out


def check_no_overlap(splits: dict[str, dict[str, pd.DataFrame]]) -> None:
    for cat, parts in splits.items():
        names = list(parts)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                inter = set(parts[a]["image"]) & set(parts[b]["image"])
                if inter:
                    raise AssertionError(f"{cat}: {len(inter)} images shared by {a} and {b}")


def save_splits(splits, out_dir: str | Path) -> pd.DataFrame:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for cat, parts in splits.items():
        for name, frame in parts.items():
            frame.to_csv(out_dir / f"{cat}_{name}.csv", index=False)
            rows.append({
                "category": cat, "split": name, "n_images": len(frame),
                "n_normal": int((frame["is_anomaly"] == 0).sum()),
                "n_anomaly": int((frame["is_anomaly"] == 1).sum()),
            })
    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / "split_summary.csv", index=False)
    return summary
