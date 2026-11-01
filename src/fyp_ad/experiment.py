"""One experiment = one model fitted and evaluated on one PCB category."""
from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .config import save_config
from .data import denormalise, load_split_frames, make_loader, VisADataset
from .metrics import image_metrics, pixel_metrics, threshold_from_validation
from .models import build_model
from .plots import heatmap_grid, roc_pr_curves, score_histogram
from .utils import MemoryMonitor, environment_info, seed_everything


@torch.no_grad()
def _score(model, loader, keep_maps=True):
    scores, labels, paths, maps, masks, imgs_t = [], [], [], [], [], 0.0
    n = 0
    for batch in loader:
        t = time.perf_counter()
        s, m = model.predict(batch["image"])
        imgs_t += time.perf_counter() - t
        n += len(s)
        scores.append(s.numpy()); labels.append(batch["label"].numpy()); paths += batch["path"]
        if keep_maps:
            maps.append(m.numpy().astype(np.float32)); masks.append(batch["mask"].numpy())
    out = {"scores": np.concatenate(scores), "labels": np.concatenate(labels), "paths": paths,
           "ms_per_image_batched": 1000 * imgs_t / max(n, 1)}
    if keep_maps:
        out["maps"], out["masks"] = np.concatenate(maps), np.concatenate(masks)
    return out


@torch.no_grad()
def _single_image_latency(model, dataset, n=20) -> float:
    n = min(n, len(dataset))
    x = dataset[0]["image"].unsqueeze(0)
    model.predict(x)  # warm-up
    times = []
    for i in range(n):
        x = dataset[i]["image"].unsqueeze(0)
        t = time.perf_counter(); model.predict(x); times.append(time.perf_counter() - t)
    return 1000 * float(np.median(times))


def run_experiment(cfg: dict, model_name: str, category: str, tag: str = "") -> Path:
    seed_everything(cfg["data"]["seed"])
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = Path(cfg["output"]["results_dir"]) / category / model_name / (stamp + (f"_{tag}" if tag else ""))
    (run_dir / "figures").mkdir(parents=True, exist_ok=True)
    save_config(cfg, run_dir / "config.yaml")
    print(f"[{model_name} | {category}] -> {run_dir}", flush=True)

    frames = load_split_frames(cfg, category)
    for name in ["train", "val"]:
        assert frames[name]["is_anomaly"].sum() == 0, f"{name} split must contain only normal images"
    train_loader = make_loader(frames["train"], cfg, shuffle=(model_name == "stfpm"))
    val_loader = make_loader(frames["val"], cfg)
    test_loader = make_loader(frames["test"], cfg)

    model = build_model(model_name, cfg)
    print("  fitting on", len(frames["train"]), "normal images", flush=True)
    with MemoryMonitor() as mem_fit:
        fit_info = model.fit(train_loader, val_loader)
    print(f"  fit done in {fit_info['fit_seconds']:.1f}s, peak RSS {mem_fit.peak_mb} MB", flush=True)

    # threshold from NORMAL validation images only
    val = _score(model, val_loader)
    threshold = threshold_from_validation(val["scores"], cfg["threshold"]["val_percentile"])
    map_floor = float(np.median(val["maps"][:, ::4, ::4]))
    val_fpr = float((val["scores"] > threshold).mean())
    del val["maps"], val["masks"]

    with MemoryMonitor() as mem_inf:
        test = _score(model, test_loader)
    latency = _single_image_latency(model, VisADataset(frames["test"], cfg["data"]["root"],
                                                       cfg["data"]["image_size"]))

    img = image_metrics(test["labels"], test["scores"], threshold)
    pix = pixel_metrics(test["masks"], test["maps"])
    metrics = {
        "model": model_name, "category": category, "run_dir": str(run_dir), "tag": tag,
        "n_train": len(frames["train"]), "n_val": len(frames["val"]),
        "n_test_normal": int((test["labels"] == 0).sum()), "n_test_anomaly": int((test["labels"] == 1).sum()),
        **img, **pix,
        "val_false_alarm_rate": val_fpr,
        "fit_seconds": fit_info["fit_seconds"],
        "peak_rss_mb_fit": mem_fit.peak_mb, "peak_rss_mb_inference": mem_inf.peak_mb,
        "ms_per_image_batched": test["ms_per_image_batched"],
        "ms_per_image_single": latency,
        "fit_info": {k: v for k, v in fit_info.items() if k != "history"},
        "environment": environment_info(),
    }
    with open(run_dir / "metrics.json", "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2, default=float)
    if "history" in fit_info:
        pd.DataFrame(fit_info["history"]).to_csv(run_dir / "training_history.csv", index=False)

    scores = pd.DataFrame({"image": test["paths"], "label": test["labels"], "score": test["scores"],
                           "flagged": (test["scores"] > threshold).astype(int), "split": "test"})
    vdf = pd.DataFrame({"image": val["paths"], "label": val["labels"], "score": val["scores"],
                        "flagged": (val["scores"] > threshold).astype(int), "split": "val"})
    pd.concat([scores, vdf]).to_csv(run_dir / "scores.csv", index=False)

    torch.save({"model": model_name, "category": category, "config": cfg, "threshold": threshold,
                "map_floor": map_floor, "state": model.state()}, run_dir / "model.pt")

    _figures(cfg, model_name, category, frames["test"], test, threshold, map_floor, run_dir)

    row = {k: v for k, v in metrics.items() if not isinstance(v, dict)}
    summary = Path(cfg["output"]["results_dir"]) / "summary.csv"
    pd.DataFrame([row]).to_csv(summary, mode="a", header=not summary.exists(), index=False)
    print("  " + "  ".join(f"{k}={metrics[k]:.3f}" for k in
          ["image_auroc", "image_ap", "recall", "false_alarm_rate", "pixel_auroc", "pixel_aupro_30"]), flush=True)
    return run_dir


def _figures(cfg, model_name, category, test_frame, test, threshold, floor, run_dir):
    title = f"{model_name} - {category}"
    fig_dir = run_dir / "figures"
    score_histogram(test["labels"], test["scores"], threshold, fig_dir / "score_hist.png", title)
    roc_pr_curves(test["labels"], test["scores"], fig_dir / "roc_pr.png", title)
    ds = VisADataset(test_frame, cfg["data"]["root"], cfg["data"]["image_size"])
    pos = {p: i for i, p in enumerate(test["paths"])}
    s, y = test["scores"], test["labels"]
    k = max(1, cfg["output"]["save_heatmaps"] // 3)
    groups = {
        "detected_defects": [i for i in np.argsort(-s) if y[i] == 1 and s[i] > threshold][:k],
        "missed_defects": [i for i in np.argsort(s) if y[i] == 1 and s[i] <= threshold][:k],
        "false_alarms": [i for i in np.argsort(-s) if y[i] == 0 and s[i] > threshold][:k],
    }
    for name, idxs in groups.items():
        if not idxs:
            continue
        items = [ds[pos[test["paths"][i]]] for i in idxs]
        heatmap_grid([denormalise(it["image"]) for it in items], [it["mask"].numpy() for it in items],
                     [test["maps"][i] for i in idxs],
                     [f"{Path(test['paths'][i]).name}  score={s[i]:.3f}" for i in idxs],
                     fig_dir / f"{name}.png", floor, threshold)
