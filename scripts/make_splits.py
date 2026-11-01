"""Create the fixed train / val / test CSVs (run once, then commit splits/ to git).

    python scripts/make_splits.py --config configs/default.yaml
"""
import argparse

import _bootstrap  # noqa: F401
from fyp_ad.config import load_config
from fyp_ad.visa import read_official_split
from fyp_ad.splits import check_no_overlap, make_splits, save_splits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)
    d = cfg["data"]
    official = read_official_split(d["root"], d["split_csv"])
    splits = make_splits(official, d["categories"], d["val_fraction"], d["seed"])
    check_no_overlap(splits)
    summary = save_splits(splits, d["splits_dir"])
    print(summary.to_string(index=False))
    print("\nTotals:\n" + summary.groupby("split")[["n_images", "n_normal", "n_anomaly"]].sum().to_string())


if __name__ == "__main__":
    main()
