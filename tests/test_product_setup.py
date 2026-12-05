"""New-product set-up: train from a folder of good images only (synthetic data)."""
import json
import os
import sys
from pathlib import Path

import pytest

os.environ.setdefault("FYP_NO_PRETRAINED", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from fyp_ad.config import load_config  # noqa: E402
from fyp_ad.inference import Detector  # noqa: E402
from fyp_ad.product import safe_name, train_product  # noqa: E402


def test_safe_name():
    assert safe_name(" Board V2! ") == "board_v2"
    with pytest.raises(ValueError):
        safe_name("!!!")


def test_train_product_from_folders(tmp_path):
    import subprocess
    subprocess.run([sys.executable, str(ROOT / "tests" / "make_synthetic_visa.py"), "--out", str(tmp_path / "v")],
                   check=True, capture_output=True)
    good = tmp_path / "v" / "pcb1" / "Data" / "Images" / "Normal"
    bad = tmp_path / "v" / "pcb1" / "Data" / "Images" / "Anomaly"
    cfg = load_config(ROOT / "configs" / "default.yaml")
    cfg["output"]["results_dir"] = str(tmp_path / "results")
    run = train_product(cfg, "My Board", good, "padim", bad)
    m = json.loads((run / "metrics.json").read_text())
    assert run.parts[-3] == "my_board" and m["n_train"] > 0
    assert 0 <= m["false_alarm_rate"] <= 1 and m["n_test_anomaly"] > 0
    det = Detector(run / "model.pt")                      # the app can load what set-up saved
    from PIL import Image
    pred = det.predict_pil(Image.open(next(bad.glob("*"))))
    assert pred.anomaly_map.shape == (det.image_size, det.image_size)


def test_too_few_images(tmp_path):
    (tmp_path / "few").mkdir()
    cfg = load_config(ROOT / "configs" / "default.yaml")
    with pytest.raises(ValueError):
        train_product(cfg, "x", tmp_path / "few", "padim")
