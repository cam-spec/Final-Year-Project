"""Generate a tiny synthetic dataset with the exact VisA folder/CSV layout.

Used only to smoke-test the pipeline end to end when the real data is not
available (e.g. CI). Results on it mean nothing scientifically.

    python tests/make_synthetic_visa.py --out data/synthetic_visa
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw


def board(rng, w=400, h=300):
    img = Image.new("RGB", (w, h), (20, 90 + int(rng.integers(-5, 5)), 40))
    d = ImageDraw.Draw(img)
    comps = []
    for gy in range(3):
        for gx in range(5):
            x0 = 30 + gx * 72 + int(rng.integers(-2, 3))
            y0 = 40 + gy * 80 + int(rng.integers(-2, 3))
            box = (x0, y0, x0 + 40, y0 + 30)
            d.rectangle(box, fill=(30, 30, 30), outline=(200, 200, 200))
            comps.append(box)
    arr = np.asarray(img, dtype=np.float32) + rng.normal(0, 4, (h, w, 3))
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)), comps


def defect(rng, img, comps):
    d = ImageDraw.Draw(img)
    mask = Image.new("L", img.size, 0)
    md = ImageDraw.Draw(mask)
    if rng.random() < 0.5:                       # missing component
        box = comps[int(rng.integers(len(comps)))]
        d.rectangle(box, fill=(20, 90, 40))
        md.rectangle(box, fill=1)
        kind = "missing"
    else:                                        # scratch
        x, y = int(rng.integers(20, 350)), int(rng.integers(20, 250))
        pts = [(x, y), (x + 40, y + 15)]
        d.line(pts, fill=(230, 220, 180), width=4)
        md.line(pts, fill=2, width=6)
        kind = "scratch"
    return img, mask, kind


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic_visa")
    ap.add_argument("--categories", default="pcb1,pcb2")
    ap.add_argument("--n_normal", type=int, default=60)
    ap.add_argument("--n_anomaly", type=int, default=12)
    args = ap.parse_args()
    root = Path(args.out)
    rng = np.random.default_rng(0)
    rows = []
    for cat in args.categories.split(","):
        nd, ad, md = (root / cat / "Data" / "Images" / "Normal", root / cat / "Data" / "Images" / "Anomaly",
                      root / cat / "Data" / "Masks" / "Anomaly")
        for p in (nd, ad, md):
            p.mkdir(parents=True, exist_ok=True)
        anno = []
        n_test_normal = args.n_anomaly
        for i in range(args.n_normal + n_test_normal):
            img, _ = board(rng)
            rel = f"{cat}/Data/Images/Normal/{i:04d}.JPG"
            img.save(root / rel, quality=95)
            split = "train" if i < args.n_normal else "test"
            rows.append([cat, split, "normal", rel, ""])
            anno.append([rel, "normal", ""])
        for i in range(args.n_anomaly):
            img, comps = board(rng)
            img, mask, kind = defect(rng, img, comps)
            rel, mrel = f"{cat}/Data/Images/Anomaly/{i:03d}.JPG", f"{cat}/Data/Masks/Anomaly/{i:03d}.png"
            img.save(root / rel, quality=95)
            mask.save(root / mrel)
            rows.append([cat, "test", "anomaly", rel, mrel])
            anno.append([rel, kind, mrel])
        pd.DataFrame(anno, columns=["image", "label", "mask"]).to_csv(root / cat / "image_anno.csv", index=False)
    (root / "split_csv").mkdir(exist_ok=True)
    pd.DataFrame(rows, columns=["object", "split", "label", "image", "mask"]).to_csv(
        root / "split_csv" / "1cls.csv", index=False)
    print(f"Synthetic VisA-format data written to {root} ({len(rows)} images)")


if __name__ == "__main__":
    main()
