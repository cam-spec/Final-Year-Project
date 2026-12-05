"""Set up a detector for a NEW product from a folder of good images.

This is the "general" side of the project: no labels, no defect examples needed.
It uses the same models, preprocessing and threshold rule as the PCB evaluation:

  * good images are split (seeded) into train / validation (and a small test hold-out
    when defect images are supplied),
  * the model is fitted on the training images only,
  * the decision threshold is the chosen percentile of NORMAL validation scores,
  * if a folder of defect images is supplied, image-level metrics are reported on the
    hold-out normals + those defects (no pixel masks, so no pixel metrics).

The run is saved in the same format as scripts/run_experiment.py, so the app's Inspect
and Compare tabs treat it like any other run.
"""
from __future__ import annotations

import json
import re
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .config import save_config
from .data import make_loader
from .metrics import image_metrics, threshold_from_validation
from .models import build_model
from .utils import MemoryMonitor, environment_info, seed_everything

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def list_images(folder: str | Path) -> list[Path]:
    folder = Path(folder).expanduser()
    if not folder.is_dir():
        raise FileNotFoundError(f"Folder not found: {folder}")
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_EXT and not p.name.startswith("."))


def safe_name(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_-]+", "_", name.strip()).strip("_").lower()
    if not s:
        raise ValueError("Give the product a name (letters, numbers, - or _).")
    return s


def _frame(paths, anomaly: int, split: str) -> pd.DataFrame:
    return pd.DataFrame({"object": "custom", "split": split, "label": "anomaly" if anomaly else "normal",
                         "image": [str(p) for p in paths], "mask": "", "is_anomaly": anomaly})


def train_product(cfg: dict, product: str, normal_folder: str | Path, model_name: str = "padim",
                  defect_folder: str | Path | None = None, min_images: int = 20,
                  progress=lambda msg: None) -> Path:
    """Fit `model_name` on good images of `product`; returns the run directory."""
    product = safe_name(product)
    cfg = json.loads(json.dumps(cfg))                    # private copy
    cfg["data"]["root"] = "/"                            # image paths below are absolute
    cfg["data"]["num_workers"] = 0                       # safe inside Streamlit on every OS
    seed = cfg["data"]["seed"]
    seed_everything(seed)

    normals = [p.resolve() for p in list_images(normal_folder)]
    defects = [p.resolve() for p in list_images(defect_folder)] if defect_folder else []
    if len(normals) < min_images:
        raise ValueError(f"Found {len(normals)} good images; at least {min_images} are needed.")

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(normals))
    normals = [normals[i] for i in order]
    n_hold = int(round(0.15 * len(normals))) if defects else 0
    n_val = max(5, int(round(cfg["data"]["val_fraction"] * len(normals))))
    hold, val, train = normals[:n_hold], normals[n_hold:n_hold + n_val], normals[n_hold + n_val:]

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = Path(cfg["output"]["results_dir"]) / product / model_name / f"{stamp}_app"
    run_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, run_dir / "config.yaml")

    progress(f"Fitting {model_name} on {len(train)} good images (validation: {len(val)})...")
    model = build_model(model_name, cfg)
    with MemoryMonitor() as mem:
        fit_info = model.fit(make_loader(_frame(train, 0, "train"), cfg, shuffle=(model_name == "stfpm")),
                             make_loader(_frame(val, 0, "val"), cfg))

    progress("Setting the decision threshold from the validation images...")
    vs, vmaps = [], []
    with torch.no_grad():
        for batch in make_loader(_frame(val, 0, "val"), cfg):
            s, m = model.predict(batch["image"])
            vs.append(s.numpy()); vmaps.append(m[:, ::4, ::4].numpy())
    vs = np.concatenate(vs)
    threshold = threshold_from_validation(vs, cfg["threshold"]["val_percentile"])
    map_floor = float(np.median(np.concatenate(vmaps)))

    metrics = {"model": model_name, "category": product, "run_dir": str(run_dir), "tag": "app",
               "source": "custom_folder", "normal_folder": str(Path(normal_folder).expanduser()),
               "n_train": len(train), "n_val": len(val), "threshold": threshold,
               "val_false_alarm_rate": float((vs > threshold).mean()),
               "fit_seconds": fit_info["fit_seconds"], "peak_rss_mb_fit": mem.peak_mb,
               "environment": environment_info()}

    rows = [{"image": str(p), "label": 0, "score": float(s), "flagged": int(s > threshold), "split": "val"}
            for p, s in zip(val, vs)]
    if defects:
        progress(f"Testing on {len(hold)} held-out good images and {len(defects)} defect images...")
        test = pd.concat([_frame(hold, 0, "test"), _frame(defects, 1, "test")], ignore_index=True)
        ts, t0 = [], time.perf_counter()
        with torch.no_grad():
            for batch in make_loader(test, cfg):
                ts.append(model.predict(batch["image"])[0].numpy())
        ts = np.concatenate(ts)
        metrics["ms_per_image_batched"] = 1000 * (time.perf_counter() - t0) / len(test)
        metrics.update(n_test_normal=len(hold), n_test_anomaly=len(defects),
                       **image_metrics(test["is_anomaly"].to_numpy(), ts, threshold))
        rows += [{"image": i, "label": int(l), "score": float(s), "flagged": int(s > threshold), "split": "test"}
                 for i, l, s in zip(test["image"], test["is_anomaly"], ts)]

    pd.DataFrame(rows).to_csv(run_dir / "scores.csv", index=False)
    with open(run_dir / "metrics.json", "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2, default=float)
    torch.save({"model": model_name, "category": product, "config": cfg, "threshold": threshold,
                "map_floor": map_floor, "state": model.state()}, run_dir / "model.pt")
    progress("Saved.")
    return run_dir
