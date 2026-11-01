"""Torch-free helpers for VisA's split CSV (used by the audit too)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = ["object", "split", "label", "image", "mask"]


def read_official_split(data_root: str | Path, split_csv: str) -> pd.DataFrame:
    """Read VisA's split CSV (e.g. split_csv/1cls.csv) into a clean DataFrame."""
    df = pd.read_csv(Path(data_root) / split_csv)
    df.columns = [c.strip().lower() for c in df.columns]
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Split CSV is missing columns {missing}; found {list(df.columns)}")
    df = df[REQUIRED_COLUMNS].copy()
    for col in ["object", "split", "label"]:
        df[col] = df[col].astype(str).str.strip().str.lower()
    df["mask"] = df["mask"].fillna("").astype(str).str.strip()
    df["image"] = df["image"].astype(str).str.strip()
    df["is_anomaly"] = (df["label"] != "normal").astype(int)
    return df
