"""Data loading for the VisA PCB categories.

One preprocessing function (`preprocess_image`) is shared by training, evaluation
and the Streamlit app, so the demo always sees exactly what the evaluation saw.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

from .visa import REQUIRED_COLUMNS, read_official_split  # noqa: E402,F401


# ---------------------------------------------------------------- preprocessing
def load_rgb(path: str | Path) -> Image.Image:
    with Image.open(path) as im:
        return im.convert("RGB")


def preprocess_image(img: Image.Image, image_size: int) -> torch.Tensor:
    """PIL RGB -> normalised float tensor (3, S, S). Plain resize, no crop."""
    img = img.convert("RGB").resize((image_size, image_size), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(arr.transpose(2, 0, 1).copy())


def preprocess_mask(mask_path: str | Path | None, image_size: int) -> torch.Tensor:
    """Mask -> binary uint8 tensor (S, S). VisA masks use 0 = background, >0 = defect."""
    if not mask_path:
        return torch.zeros(image_size, image_size, dtype=torch.uint8)
    with Image.open(mask_path) as m:
        m = m.convert("L").resize((image_size, image_size), Image.NEAREST)
        arr = (np.asarray(m) > 0).astype(np.uint8)
    return torch.from_numpy(arr)


def denormalise(t: torch.Tensor) -> np.ndarray:
    """Normalised tensor (3,S,S) -> uint8 HxWx3 for plotting."""
    arr = t.numpy().transpose(1, 2, 0) * IMAGENET_STD + IMAGENET_MEAN
    return (np.clip(arr, 0, 1) * 255).astype(np.uint8)


# ---------------------------------------------------------------- dataset
class VisADataset(Dataset):
    def __init__(self, frame: pd.DataFrame, data_root: str | Path, image_size: int):
        self.frame = frame.reset_index(drop=True)
        self.root = Path(data_root)
        self.image_size = image_size

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, idx: int) -> dict:
        row = self.frame.iloc[idx]
        image = preprocess_image(load_rgb(self.root / row["image"]), self.image_size)
        mask_path = self.root / row["mask"] if row["mask"] else None
        mask = preprocess_mask(mask_path, self.image_size)
        return {
            "image": image,
            "mask": mask,
            "label": int(row["is_anomaly"]),
            "path": str(row["image"]),
        }


def make_loader(frame, cfg: dict, shuffle: bool = False) -> DataLoader:
    d = cfg["data"]
    ds = VisADataset(frame, d["root"], d["image_size"])
    return DataLoader(
        ds,
        batch_size=d["batch_size"],
        shuffle=shuffle,
        num_workers=d.get("num_workers", 0),
        generator=torch.Generator().manual_seed(d["seed"]) if shuffle else None,
    )


def load_split_frames(cfg: dict, category: str) -> dict[str, pd.DataFrame]:
    """Load our saved train/val/test CSVs for one category (made by scripts/make_splits.py)."""
    sdir = Path(cfg["data"]["splits_dir"])
    frames = {}
    for name in ["train", "val", "test"]:
        path = sdir / f"{category}_{name}.csv"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found - run scripts/make_splits.py first.")
        f = pd.read_csv(path, keep_default_na=False)
        frames[name] = f
    return frames
