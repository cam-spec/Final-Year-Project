"""Load a saved run and score single images. Used by the Streamlit app and the
consistency check, and built on the same preprocessing as the evaluation."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .data import preprocess_image
from .models import build_model


@dataclass
class Prediction:
    score: float
    flagged: bool
    anomaly_map: np.ndarray        # (S, S) raw anomaly scores
    display_map: np.ndarray        # (S, S) scaled 0..1 for display (1 = at/above threshold)


class Detector:
    def __init__(self, artefact_path: str | Path):
        art = torch.load(artefact_path, map_location="cpu", weights_only=False)
        self.cfg = art["config"]
        self.model_name = art["model"]
        self.category = art["category"]
        self.threshold = float(art["threshold"])
        self.map_floor = float(art["map_floor"])
        self.image_size = self.cfg["data"]["image_size"]
        self.model = build_model(self.model_name, self.cfg)
        self.model.load_state(art["state"])

    @torch.no_grad()
    def predict_tensor(self, batch: torch.Tensor):
        return self.model.predict(batch)

    def predict_pil(self, img: Image.Image) -> Prediction:
        x = preprocess_image(img, self.image_size).unsqueeze(0)
        scores, maps = self.predict_tensor(x)
        amap = maps[0].numpy()
        disp = np.clip((amap - self.map_floor) / max(self.threshold - self.map_floor, 1e-8), 0, 1)
        score = float(scores[0])
        return Prediction(score, score > self.threshold, amap, disp)
