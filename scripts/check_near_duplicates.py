"""Check whether near-duplicate candidates that cross train/val/test are real copies.

The audit's average-hash flags boards that look alike, which aligned PCB photos always do.
This script measures the actual pixel difference (mean absolute error on 128x128 greyscale,
0-255 scale) between every flagged pair that crosses splits, so a copy (MAE close to 0) can be
told apart from a different board of the same design.

    python scripts/check_near_duplicates.py
    python scripts/check_near_duplicates.py --copy-mae 2.0

Writes audit/near_duplicate_pairs.csv and audit/near_duplicates.png.
"""
import argparse
from itertools import combinations
from pathlib import Path

import _bootstrap  # noqa: F401
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from fyp_ad.config import load_config

SIZE = 128


def grey(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("L").resize((SIZE, SIZE), Image.BILINEAR), dtype=np.float32)


def ahash(g):
    small = np.asarray(Image.fromarray(g.astype(np.uint8)).resize((8, 8), Image.BILINEAR), dtype=np.float32)
    return "".join("1" if v else "0" for v in (small > small.mean()).ravel())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--copy-mae", type=float, default=2.0, help="MAE below this counts as a copy")
    ap.add_argument("--out", default="audit")
    ap.add_argument("overrides", nargs="*", help="e.g. data.root=data/VisA")
    args = ap.parse_args()

    cfg = load_config(args.config, args.overrides)
    root = Path(cfg["data"]["root"])
    splits_dir = Path(cfg["data"]["splits_dir"])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = pd.concat([pd.read_csv(p) for p in sorted(splits_dir.glob("*_*.csv"))
                      if p.stem.split("_")[-1] in {"train", "val", "test"}], ignore_index=True)
    print(f"{len(rows)} images in the split files")

    imgs, hashes = {}, {}
    for i, r in rows.iterrows():
        g = grey(root / r["image"])
        imgs[i], hashes[i] = g, ahash(g)
    rows["ahash"] = pd.Series(hashes)

    pairs = []
    for (cat, h), grp in rows.groupby(["object", "ahash"]):
        for a, b in combinations(grp.index, 2):
            if rows.at[a, "split"] == rows.at[b, "split"]:
                continue
            mae = float(np.abs(imgs[a] - imgs[b]).mean())
            pairs.append({"object": cat, "image_a": rows.at[a, "image"], "split_a": rows.at[a, "split"],
                          "image_b": rows.at[b, "image"], "split_b": rows.at[b, "split"], "mae": round(mae, 2)})

    df = pd.DataFrame(pairs, columns=["object", "image_a", "split_a", "image_b", "split_b", "mae"])
    df = df.sort_values("mae").reset_index(drop=True)
    df.to_csv(out / "near_duplicate_pairs.csv", index=False)

    groups = rows.groupby(["object", "ahash"]).filter(lambda g: g["split"].nunique() > 1)
    n_groups = groups.groupby(["object", "ahash"]).ngroups
    copies = int((df["mae"] < args.copy_mae).sum())
    print(f"near-duplicate groups crossing splits: {n_groups}")
    print(f"cross-split pairs checked: {len(df)}")
    if len(df):
        print(f"smallest MAE: {df['mae'].min():.2f} / 255")
        print(df.groupby("object")["mae"].agg(["count", "min", "median"]).to_string())
    print(f"pairs below copy threshold (MAE < {args.copy_mae}): {copies}")
    print("verdict:", "possible leakage - inspect these pairs" if copies else "no copies across splits")

    top = df.head(6)
    if len(top):
        fig, axes = plt.subplots(len(top), 2, figsize=(6, 3 * len(top)), squeeze=False)
        for k, r in top.iterrows():
            for j, side in enumerate("ab"):
                with Image.open(root / r[f"image_{side}"]) as im:
                    axes[k, j].imshow(im.convert("RGB"))
                axes[k, j].set_title(f"{r['split_' + side]}: {Path(r['image_' + side]).name}", fontsize=8)
                axes[k, j].axis("off")
            axes[k, 0].text(0, -0.15, f"{r['object']}  MAE {r['mae']:.1f}", transform=axes[k, 0].transAxes, fontsize=8)
        fig.suptitle("Closest cross-split pairs (lower MAE = more alike)")
        fig.tight_layout()
        fig.savefig(out / "near_duplicates.png", dpi=120)
    print(f"wrote {out / 'near_duplicate_pairs.csv'}")


if __name__ == "__main__":
    main()
