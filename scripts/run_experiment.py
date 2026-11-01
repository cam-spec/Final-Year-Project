"""Fit and evaluate models.

    python scripts/run_experiment.py --model padim --category pcb1
    python scripts/run_experiment.py --model all --category all --tag final
    python scripts/run_experiment.py --model patchcore --category pcb1 models.patchcore.backbone=resnet18
"""
import argparse

import _bootstrap  # noqa: F401
from fyp_ad.config import load_config
from fyp_ad.experiment import run_experiment
from fyp_ad.models import MODELS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--model", default="padim", help="padim | patchcore | stfpm | all")
    ap.add_argument("--category", default="pcb1", help="pcb1..pcb4 | all")
    ap.add_argument("--tag", default="", help="label for the run, e.g. pilot or final")
    ap.add_argument("overrides", nargs="*", help="dotted overrides, e.g. data.image_size=224")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)
    models = list(MODELS) if args.model == "all" else args.model.split(",")
    cats = cfg["data"]["categories"] if args.category == "all" else args.category.split(",")
    for cat in cats:
        for m in models:
            run_experiment(cfg, m, cat, args.tag)


if __name__ == "__main__":
    main()
