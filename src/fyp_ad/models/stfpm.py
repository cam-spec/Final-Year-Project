"""STFPM (Wang et al., 2021): student-teacher feature pyramid matching.

A frozen ImageNet-pretrained teacher and a randomly initialised student of the
same architecture. The student learns to reproduce the teacher's normalised
features on normal images; large student-teacher discrepancies mark anomalies.
Early stopping uses the loss on NORMAL validation images only.
"""
from __future__ import annotations

import copy
import time

import torch
import torch.nn.functional as F

from ..features import FeatureExtractor
from .base import AnomalyModel


class STFPM(AnomalyModel):
    name = "stfpm"

    def __init__(self, cfg: dict, image_size: int, sigma: float, seed: int = 42):
        super().__init__(cfg, image_size, sigma)
        torch.manual_seed(seed)
        self.teacher = FeatureExtractor(cfg["backbone"], cfg["layers"], pretrained=True)
        self.student = FeatureExtractor(cfg["backbone"], cfg["layers"], pretrained=False,
                                        trainable=True)

    def _pairs(self, images):
        with torch.no_grad():
            t = self.teacher(images)
        s = self.student(images)
        return [(F.normalize(t[l], dim=1), F.normalize(s[l], dim=1)) for l in self.cfg["layers"]]

    @staticmethod
    def _loss(pairs):
        return sum(0.5 * ((t - s) ** 2).sum(1).mean() for t, s in pairs)

    def fit(self, train_loader, val_loader=None) -> dict:
        c = self.cfg
        opt = torch.optim.SGD(self.student.parameters(), lr=c["lr"], momentum=c["momentum"],
                              weight_decay=c["weight_decay"])
        best, best_state, bad, history = float("inf"), None, 0, []
        t0 = time.perf_counter()
        for epoch in range(c["epochs"]):
            self.student.train()
            tr = []
            for batch in train_loader:
                loss = self._loss(self._pairs(batch["image"]))
                opt.zero_grad()
                loss.backward()
                opt.step()
                tr.append(loss.item())
            val = float("nan")
            if val_loader is not None:
                self.student.eval()
                with torch.no_grad():
                    vl = [self._loss(self._pairs(b["image"])).item() for b in val_loader]
                val = sum(vl) / len(vl)
            monitor = val if val_loader is not None else sum(tr) / len(tr)
            history.append({"epoch": epoch + 1, "train_loss": sum(tr) / len(tr), "val_loss": val})
            print(f"  epoch {epoch + 1:3d}  train {history[-1]['train_loss']:.4f}  val {val:.4f}", flush=True)
            if monitor < best - 1e-5:
                best, best_state, bad = monitor, copy.deepcopy(self.student.state_dict()), 0
            else:
                bad += 1
                if bad >= c["patience"]:
                    break
        if best_state is not None:
            self.student.load_state_dict(best_state)
        self.student.eval()
        return {"epochs_run": len(history), "best_monitor_loss": best, "history": history,
                "fit_seconds": time.perf_counter() - t0}

    @torch.no_grad()
    def raw_maps(self, images):
        self.student.eval()
        size = (self.image_size, self.image_size)
        amap = torch.ones(images.shape[0], *size)
        for t, s in self._pairs(images):
            layer = 0.5 * ((t - s) ** 2).sum(1, keepdim=True)
            amap *= F.interpolate(layer, size=size, mode="bilinear", align_corners=False).squeeze(1)
        return amap, None

    def state(self):
        return {"student": self.student.state_dict()}

    def load_state(self, state):
        self.student.load_state_dict(state["student"])
        self.student.eval()
