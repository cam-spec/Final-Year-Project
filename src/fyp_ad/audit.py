"""Dataset audit: counts, readability, image/mask alignment, duplicates, defect types.

Produces evidence for the process portfolio and the midpoint report.
"""
from __future__ import annotations

import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def _ahash(img: Image.Image, size: int = 16) -> str:
    g = np.asarray(img.convert("L").resize((size, size), Image.BILINEAR), dtype=np.float32)
    bits = (g > g.mean()).flatten()
    return np.packbits(bits).tobytes().hex()


def _check_row(root: Path, row: dict) -> dict:
    res = {"image": row["image"], "object": row["object"], "split": row["split"],
           "label": row["label"], "mask": row["mask"]}
    ip = root / row["image"]
    res["image_exists"] = ip.exists()
    res["image_ok"] = False
    if res["image_exists"]:
        try:
            raw = ip.read_bytes()
            res["md5"] = hashlib.md5(raw).hexdigest()
            with Image.open(ip) as im:
                im.load()
                res["width"], res["height"], res["mode"] = im.width, im.height, im.mode
                res["ahash"] = _ahash(im)
            res["image_ok"] = True
        except Exception as exc:  # noqa: BLE001 - we want to record any failure
            res["error"] = f"image: {exc}"
    is_anom = row["label"] != "normal"
    res["mask_expected"] = is_anom
    res["mask_exists"] = bool(row["mask"]) and (root / row["mask"]).exists()
    res["mask_ok"] = not is_anom  # normal images need no mask
    if res["mask_exists"]:
        try:
            with Image.open(root / row["mask"]) as m:
                arr = np.asarray(m.convert("L"))
            res["mask_width"], res["mask_height"] = arr.shape[1], arr.shape[0]
            res["mask_values"] = ",".join(str(v) for v in np.unique(arr)[:10])
            res["mask_defect_fraction"] = float((arr > 0).mean())
            same_size = res.get("width") == arr.shape[1] and res.get("height") == arr.shape[0]
            res["mask_size_matches"] = bool(same_size)
            res["mask_ok"] = bool(same_size and (arr > 0).any())
        except Exception as exc:  # noqa: BLE001
            res["error"] = f"mask: {exc}"
            res["mask_ok"] = False
    return res


def audit_dataset(official: pd.DataFrame, data_root: str | Path, categories: list[str],
                  workers: int = 8) -> tuple[pd.DataFrame, dict]:
    root = Path(data_root)
    sub = official[official["object"].isin(categories)]
    rows = sub.to_dict("records")
    with ThreadPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(lambda r: _check_row(root, r), rows))
    rep = pd.DataFrame(results)

    findings: dict = {}
    # exact and near duplicates (and whether they cross splits -> leakage risk)
    for key, name in [("md5", "exact_duplicates"), ("ahash", "near_duplicates")]:
        if key in rep:
            grp = rep.dropna(subset=[key]).groupby(key)
            dups = grp.filter(lambda g: len(g) > 1)
            cross = grp.filter(lambda g: g["split"].nunique() > 1)
            findings[name] = int(dups[key].nunique())
            findings[f"{name}_crossing_splits"] = int(cross[key].nunique())
            if not cross.empty:
                findings[f"{name}_examples"] = cross.sort_values(key)[["image", "split"]].head(10).values.tolist()
    # files on disk not listed in the CSV
    listed = set(sub["image"]) | set(sub["mask"])
    orphans = []
    for cat in categories:
        cdir = root / cat
        if cdir.exists():
            for p in cdir.rglob("*"):
                if p.suffix.lower() in IMG_EXT:
                    rel = p.relative_to(root).as_posix()
                    if rel not in listed:
                        orphans.append(rel)
    findings["files_not_in_csv"] = len(orphans)
    findings["files_not_in_csv_examples"] = orphans[:10]
    findings["defect_types"] = defect_type_counts(root, categories)
    return rep, findings


def defect_type_counts(root: Path, categories: list[str]) -> dict:
    """VisA ships <category>/image_anno.csv with a 'label' column (e.g. 'missing;scratch')."""
    out = {}
    for cat in categories:
        p = root / cat / "image_anno.csv"
        if not p.exists():
            continue
        df = pd.read_csv(p)
        df.columns = [c.strip().lower() for c in df.columns]
        if "label" not in df:
            continue
        labels = df["label"].fillna("").astype(str)
        counts: dict[str, int] = {}
        multi = 0
        for lab in labels:
            parts = [x.strip() for x in lab.replace(",", ";").split(";") if x.strip()]
            if lab.strip().lower() == "normal" or not parts:
                continue
            multi += len(parts) > 1
            for part in parts:
                counts[part] = counts.get(part, 0) + 1
        out[cat] = {"types": dict(sorted(counts.items(), key=lambda kv: -kv[1])),
                    "images_with_multiple_types": multi}
    return out


def summarise(rep: pd.DataFrame) -> pd.DataFrame:
    g = rep.groupby(["object", "split", "label"])
    summ = g.agg(
        n=("image", "count"),
        unreadable=("image_ok", lambda s: int((~s.astype(bool)).sum())),
        missing_or_bad_mask=("mask_ok", lambda s: int((~s.astype(bool)).sum())),
        min_w=("width", "min"), max_w=("width", "max"),
        min_h=("height", "min"), max_h=("height", "max"),
    ).reset_index()
    if "mask_defect_fraction" in rep:
        frac = rep.groupby(["object", "split", "label"])["mask_defect_fraction"].median()
        summ = summ.merge(frac.rename("median_defect_area_pct").mul(100).round(3).reset_index(),
                          on=["object", "split", "label"], how="left")
    return summ
