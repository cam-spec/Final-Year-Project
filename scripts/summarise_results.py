"""Build the comparison table (latest run per model x category, optionally by tag).

    python scripts/summarise_results.py --tag final
"""
import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

COLS = ["image_auroc", "image_ap", "precision", "recall", "f1", "false_alarm_rate",
        "missed_defect_rate", "pixel_auroc", "pixel_ap", "pixel_aupro_30",
        "fit_seconds", "ms_per_image_single", "peak_rss_mb_fit"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()
    df = pd.read_csv(Path(args.results) / "summary.csv", keep_default_na=False, na_values=[""])
    if args.tag:
        df = df[df["tag"].astype(str) == args.tag]
    df = df.sort_values("run_dir").groupby(["model", "category"]).tail(1)
    table = df[["model", "category"] + COLS].sort_values(["category", "model"])
    mean = table.groupby("model")[COLS].mean().reset_index().assign(category="mean")
    table = pd.concat([table, mean[["model", "category"] + COLS]])
    out = Path(args.results)
    table.to_csv(out / "comparison.csv", index=False)
    (out / "comparison.md").write_text(table.round(3).to_markdown(index=False))
    print(table.round(3).to_string(index=False))
    piv = table[table.category != "mean"].pivot(index="category", columns="model", values="image_auroc")
    ax = piv.plot.bar(figsize=(7, 3.5), ylim=(0.5, 1.0), rot=0)
    ax.set_ylabel("image AUROC"); ax.set_title("Image-level AUROC by category")
    plt.tight_layout(); plt.savefig(out / "comparison_image_auroc.png", dpi=110)


if __name__ == "__main__":
    main()
