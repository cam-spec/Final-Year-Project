"""Audit the VisA PCB data and write evidence to audit/.

    python scripts/audit_dataset.py --config configs/default.yaml
"""
import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from fyp_ad.audit import audit_dataset, summarise
from fyp_ad.config import load_config
from fyp_ad.visa import read_official_split


def example_grid(rep, root, out, n=4):
    cats = sorted(rep["object"].unique())
    fig, axes = plt.subplots(len(cats), n * 2, figsize=(2.2 * n * 2, 2.4 * len(cats)), squeeze=False)
    for r, cat in enumerate(cats):
        normal = rep[(rep.object == cat) & (rep.label == "normal") & rep.image_ok].head(n)
        anom = rep[(rep.object == cat) & (rep.label != "normal") & rep.image_ok & rep.mask_ok].head(n)
        for c, (_, row) in enumerate(normal.iterrows()):
            axes[r, c].imshow(Image.open(root / row.image).convert("RGB").resize((256, 256)))
            axes[r, c].set_title(f"{cat} normal", fontsize=7)
        for c, (_, row) in enumerate(anom.iterrows()):
            img = np.asarray(Image.open(root / row.image).convert("RGB").resize((256, 256)))
            m = np.asarray(Image.open(root / row["mask"]).convert("L").resize((256, 256), Image.NEAREST)) > 0
            over = img.copy(); over[m] = (0.5 * over[m] + [127, 0, 0]).astype(np.uint8)
            axes[r, n + c].imshow(over); axes[r, n + c].set_title(f"{cat} defect + mask", fontsize=7)
        for a in axes[r]:
            a.axis("off")
    fig.tight_layout(); fig.savefig(out, dpi=100); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--out", default="audit")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)
    d = cfg["data"]
    root, out = Path(d["root"]), Path(args.out)
    out.mkdir(exist_ok=True)
    official = read_official_split(root, d["split_csv"])
    print(f"Split CSV rows: {len(official)}; auditing categories {d['categories']} ...")
    rep, findings = audit_dataset(official, root, d["categories"])
    rep.to_csv(out / "audit_per_image.csv", index=False)
    summ = summarise(rep)
    summ.to_csv(out / "audit_summary.csv", index=False)
    findings["totals"] = {
        "images": int(len(rep)), "normal": int((rep.label == "normal").sum()),
        "anomalous": int((rep.label != "normal").sum()),
        "unreadable_images": int((~rep.image_ok.astype(bool)).sum()),
        "anomalies_missing_or_bad_mask": int(((rep.label != "normal") & ~rep.mask_ok.astype(bool)).sum()),
        "mask_size_mismatches": int((rep.get("mask_size_matches") == False).sum()),  # noqa: E712
        "distinct_image_sizes": rep.dropna(subset=["width"]).groupby(["width", "height"]).size()
                                   .rename("n").reset_index().astype(int).values.tolist(),
    }
    with open(out / "audit_findings.json", "w") as fh:
        json.dump(findings, fh, indent=2, default=str)
    example_grid(rep, root, out / "examples.png")
    print(summ.to_string(index=False))
    print(json.dumps(findings["totals"], indent=2, default=str))
    for k in ["exact_duplicates", "exact_duplicates_crossing_splits", "near_duplicates",
              "near_duplicates_crossing_splits", "files_not_in_csv"]:
        print(f"{k}: {findings.get(k)}")
    print(f"\nWritten to {out.resolve()}")


if __name__ == "__main__":
    main()
