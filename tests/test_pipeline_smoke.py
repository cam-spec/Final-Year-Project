"""End-to-end smoke test on synthetic VisA-format data (random backbone weights).

Checks the pipeline runs and that saved models reproduce their evaluation scores.
It says nothing about real performance.
"""
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def _run(args, tmp, env):
    subprocess.run([sys.executable, *args], cwd=ROOT, env=env, check=True)


def test_pipeline_end_to_end(tmp_path):
    env = {**os.environ, "FYP_NO_PRETRAINED": "1", "PYTHONWARNINGS": "ignore"}
    data, splits, res = tmp_path / "visa", tmp_path / "splits", tmp_path / "results"
    _run(["tests/make_synthetic_visa.py", "--out", str(data), "--categories", "pcb1",
          "--n_normal", "30", "--n_anomaly", "6"], tmp_path, env)
    common = [f"data.root={data}", f"data.splits_dir={splits}", "data.categories=[pcb1]"]
    _run(["scripts/audit_dataset.py", "--out", str(tmp_path / "audit"), *common], tmp_path, env)
    _run(["scripts/make_splits.py", *common], tmp_path, env)
    _run(["scripts/run_experiment.py", "--model", "padim,patchcore,stfpm", "--category", "pcb1",
          *common, f"output.results_dir={res}", "data.num_workers=0", "data.batch_size=8",
          "models.stfpm.epochs=1", "models.patchcore.backbone=resnet18",
          "models.patchcore.feature_dim=384"], tmp_path, env)
    summary = pd.read_csv(res / "summary.csv")
    assert set(summary["model"]) == {"padim", "patchcore", "stfpm"}
    assert summary["image_auroc"].between(0, 1).all()
    for run in res.glob("pcb1/*/*/"):
        _run(["scripts/check_consistency.py", str(run), "-n", "4"], tmp_path, env)
