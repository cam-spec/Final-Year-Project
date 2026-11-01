import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fyp_ad.metrics import aupro, image_metrics, pixel_metrics, threshold_from_validation  # noqa: E402
from fyp_ad.splits import check_no_overlap, make_splits  # noqa: E402


def _masks(n=10, s=32, seed=0):
    rng = np.random.default_rng(seed)
    masks = np.zeros((n, s, s), np.uint8)
    for m in masks[: n // 2]:
        y, x = rng.integers(0, s - 8, 2)
        m[y:y + 6, x:x + 6] = 1
    return masks


def test_perfect_map_scores_one():
    masks = _masks()
    maps = masks.astype(np.float32) + 0.01 * np.random.default_rng(1).random(masks.shape)
    pm = pixel_metrics(masks, maps)
    assert pm["pixel_auroc"] == pytest.approx(1.0)
    assert pm["pixel_aupro_30"] == pytest.approx(1.0, abs=1e-3)


def test_random_map_aupro_near_chance():
    masks = _masks(n=40, s=64)
    maps = np.random.default_rng(2).random(masks.shape).astype(np.float32)
    # random scores: PRO ~= FPR, so normalised area up to 0.3 is ~0.15
    assert aupro(masks, maps) == pytest.approx(0.15, abs=0.03)


def test_image_metrics_confusion():
    y = [0, 0, 0, 1, 1, 1]
    s = [0.1, 0.2, 0.9, 0.8, 0.95, 0.3]
    m = image_metrics(y, s, threshold=0.5)
    assert (m["tp"], m["fp"], m["tn"], m["fn"]) == (2, 1, 2, 1)
    assert m["false_alarm_rate"] == pytest.approx(1 / 3)
    assert m["missed_defect_rate"] == pytest.approx(1 / 3)


def test_threshold_percentile():
    assert threshold_from_validation(np.arange(101), 95) == pytest.approx(95)


def test_splits_disjoint_and_normal_only():
    rows = [{"object": "pcb1", "split": "train", "label": "normal", "image": f"n{i}", "mask": "",
             "is_anomaly": 0} for i in range(100)]
    rows += [{"object": "pcb1", "split": "test", "label": "anomaly", "image": f"a{i}", "mask": f"m{i}",
              "is_anomaly": 1} for i in range(10)]
    df = pd.DataFrame(rows)
    sp = make_splits(df, ["pcb1"], 0.2, 42)
    check_no_overlap(sp)
    assert len(sp["pcb1"]["val"]) == 20 and len(sp["pcb1"]["train"]) == 80
    assert sp["pcb1"]["val"]["is_anomaly"].sum() == 0
    again = make_splits(df, ["pcb1"], 0.2, 42)
    assert list(again["pcb1"]["val"]["image"]) == list(sp["pcb1"]["val"]["image"])
