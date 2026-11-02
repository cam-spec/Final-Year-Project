"""Turn any image-folder dataset into the VisA-style split CSV, so the whole
pipeline (audit, splits, models, evaluation, app) runs on a new domain unchanged.

Two layouts are supported:

1) MVTec-style (MVTec AD, MVTec AD 2, many others):
     <root>/<category>/train/good/*.png            normal training images
     <root>/<category>/validation/good/*.png       (optional, added to the training pool)
     <root>/<category>/test[_public]/good/*.png     normal test images
     <root>/<category>/test[_public]/<defect>/*.png defective test images
     masks: <category>/ground_truth/<defect>/<stem>_mask.png
            or <testdir>/ground_truth/<defect>/<stem>_mask.png (optional)

   python scripts/make_folder_split.py mvtec --root data/mvtec_ad_2 --categories can,fruit_jelly

2) Two folders (e.g. SDNET2018 cracked / uncracked, any normal vs defect set):
     python scripts/make_folder_split.py folders --root data/SDNET2018 --category decks \
         --normal D/UD --defect D/CD [--masks D/masks] [--test-normal 0.2]
   A seeded share of the normal images is held out as normal test images; all
   defect images are test-only. Masks are optional (no masks -> no pixel metrics).

Both write <root>/split_csv/1cls.csv. Then use data.root=<root> data.categories=[...]
with the usual scripts.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _images(d: Path):
    return sorted(p for p in d.iterdir() if p.is_file() and p.suffix.lower() in EXT) if d.is_dir() else []


def _find_mask(root: Path, cat_dir: Path, test_dir: Path, defect: str, stem: str) -> str:
    for base in (cat_dir / "ground_truth" / defect, test_dir / "ground_truth" / defect):
        for name in (f"{stem}_mask.png", f"{stem}.png"):
            p = base / name
            if p.exists():
                return p.relative_to(root).as_posix()
    return ""


def mvtec_rows(root: Path, categories: list[str]) -> list[list[str]]:
    rows = []
    for cat in categories:
        cdir = root / cat
        if not cdir.is_dir():
            raise SystemExit(f"Category folder not found: {cdir}")
        for sub in ("train/good", "validation/good"):
            rows += [[cat, "train", "normal", p.relative_to(root).as_posix(), ""] for p in _images(cdir / sub)]
        tdirs = [d for d in (cdir / "test", cdir / "test_public") if d.is_dir()]
        if not tdirs:
            raise SystemExit(f"No test/ or test_public/ folder in {cdir}")
        for tdir in tdirs:
            for d in sorted(x for x in tdir.iterdir() if x.is_dir() and x.name != "ground_truth"):
                normal = d.name == "good"
                for p in _images(d):
                    mask = "" if normal else _find_mask(root, cdir, tdir, d.name, p.stem)
                    rows.append([cat, "test", "normal" if normal else d.name, p.relative_to(root).as_posix(), mask])
    return rows


def folder_rows(root: Path, cat: str, normal: str, defect: str, masks: str | None,
                test_normal: float, seed: int) -> list[list[str]]:
    norm = _images(root / normal)
    bad = _images(root / defect)
    if not norm or not bad:
        raise SystemExit(f"Found {len(norm)} normal and {len(bad)} defect images - check the paths.")
    idx = np.random.default_rng(seed).permutation(len(norm))
    n_test = int(round(len(norm) * test_normal))
    test_set = set(idx[:n_test].tolist())
    rows = [[cat, "test" if i in test_set else "train", "normal", p.relative_to(root).as_posix(), ""]
            for i, p in enumerate(norm)]
    for p in bad:
        m = ""
        if masks:
            for name in (f"{p.stem}_mask.png", f"{p.stem}.png"):
                if (root / masks / name).exists():
                    m = (Path(masks) / name).as_posix()
                    break
        rows.append([cat, "test", "defect", p.relative_to(root).as_posix(), m])
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="layout", required=True)
    a = sub.add_parser("mvtec")
    a.add_argument("--root", required=True)
    a.add_argument("--categories", required=True, help="comma-separated")
    b = sub.add_parser("folders")
    b.add_argument("--root", required=True)
    b.add_argument("--category", required=True)
    b.add_argument("--normal", required=True)
    b.add_argument("--defect", required=True)
    b.add_argument("--masks", default=None)
    b.add_argument("--test-normal", type=float, default=0.2)
    b.add_argument("--seed", type=int, default=42)
    for p in (a, b):
        p.add_argument("--append", action="store_true", help="add to an existing 1cls.csv")
    args = ap.parse_args()

    root = Path(args.root)
    if args.layout == "mvtec":
        rows = mvtec_rows(root, args.categories.split(","))
    else:
        rows = folder_rows(root, args.category, args.normal, args.defect, args.masks,
                           args.test_normal, args.seed)
    df = pd.DataFrame(rows, columns=["object", "split", "label", "image", "mask"])
    out = root / "split_csv" / "1cls.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.append and out.exists():
        old = pd.read_csv(out, keep_default_na=False)
        df = pd.concat([old[~old["object"].isin(df["object"].unique())], df])
    df.to_csv(out, index=False)
    summary = df.assign(defect=df["label"] != "normal").groupby(["object", "split", "defect"]).size()
    print(summary.to_string())
    missing = ((df["label"] != "normal") & (df["mask"] == "")).sum()
    if missing:
        print(f"\nNote: {missing} defect images have no mask -> pixel metrics will be NaN for them.")
    print(f"\nWrote {out}. Next: python scripts/make_splits.py data.root={root} "
          f"\"data.categories=[{','.join(df['object'].unique())}]\" data.splits_dir=splits_<name>")


if __name__ == "__main__":
    main()
