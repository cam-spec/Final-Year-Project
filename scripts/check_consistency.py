"""Check that the app's single-image inference reproduces the evaluation scores.

    python scripts/check_consistency.py results/pcb1/padim/<run>/
"""
import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
import pandas as pd

from fyp_ad.data import load_rgb
from fyp_ad.inference import Detector


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("-n", type=int, default=20)
    args = ap.parse_args()
    run = Path(args.run_dir)
    det = Detector(run / "model.pt")
    root = Path(det.cfg["data"]["root"])
    scores = pd.read_csv(run / "scores.csv")
    sample = scores[scores.split == "test"].sample(min(args.n, len(scores)), random_state=0)
    diffs = []
    for _, r in sample.iterrows():
        p = det.predict_pil(load_rgb(root / r.image))
        diffs.append(abs(p.score - r.score) / max(abs(r.score), 1e-8))
    print(f"max relative difference over {len(diffs)} images: {max(diffs):.2e}")
    ok = max(diffs) < 1e-3
    print("PASS - app inference matches evaluation" if ok else "FAIL - investigate preprocessing")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
