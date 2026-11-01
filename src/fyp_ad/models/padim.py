"""PaDiM (Defard et al., 2020): a multivariate Gaussian per patch position.

Memory-efficient fit: mean and covariance are accumulated batch by batch
(running sums), so embeddings for the whole training set are never held in RAM.
"""
from __future__ import annotations

import time

import torch
import torch.nn.functional as F

from ..features import FeatureExtractor
from .base import AnomalyModel


class PaDiM(AnomalyModel):
    name = "padim"

    def __init__(self, cfg: dict, image_size: int, sigma: float, seed: int = 42):
        super().__init__(cfg, image_size, sigma)
        self.extractor = FeatureExtractor(cfg["backbone"], cfg["layers"])
        total = sum(self.extractor.channels)
        d = min(cfg["reduced_dim"], total)
        g = torch.Generator().manual_seed(seed)
        self.channel_idx = torch.randperm(total, generator=g)[:d].sort().values
        self.mean = None
        self.inv_cov = None
        self.grid = None

    def _embed(self, images: torch.Tensor) -> torch.Tensor:
        feats = self.extractor(images)
        maps = [feats[l] for l in self.cfg["layers"]]
        size = maps[0].shape[-2:]
        maps = [m if m.shape[-2:] == size else F.interpolate(m, size=size, mode="nearest") for m in maps]
        emb = torch.cat(maps, dim=1)[:, self.channel_idx]          # (B, d, h, w)
        self.grid = tuple(size)
        return emb.flatten(2).permute(0, 2, 1)                     # (B, P, d)

    @torch.no_grad()
    def fit(self, train_loader, val_loader=None) -> dict:
        t0 = time.perf_counter()
        n, s1, s2 = 0, None, None
        for batch in train_loader:
            emb = self._embed(batch["image"]).double()
            if s1 is None:
                s1 = torch.zeros(emb.shape[1:], dtype=torch.float64)
                s2 = torch.zeros(emb.shape[1], emb.shape[2], emb.shape[2], dtype=torch.float64)
            s1 += emb.sum(0)
            e = emb.permute(1, 0, 2)                                # (P, B, d)
            s2 += torch.bmm(e.transpose(1, 2), e)                   # (P, d, d) without a 4-D temp
            n += emb.shape[0]
        mean = s1 / n
        # covariance computed in place on s2 to keep peak memory low
        s2.baddbmm_(mean.unsqueeze(2), mean.unsqueeze(1), alpha=-n)
        s2.div_(n - 1)
        s2.diagonal(dim1=1, dim2=2).add_(self.cfg["cov_eps"])
        self.mean = mean.float()
        self.inv_cov = torch.linalg.inv(s2.float())
        del s2
        return {"n_train_images": n, "patch_grid": list(self.grid),
                "embedding_dim": int(self.mean.shape[1]), "fit_seconds": time.perf_counter() - t0}

    @torch.no_grad()
    def raw_maps(self, images):
        emb = self._embed(images)
        diff = (emb - self.mean.unsqueeze(0)).permute(1, 0, 2)    # (P, B, d)
        m = (torch.bmm(diff, self.inv_cov) * diff).sum(-1)         # (P, B) squared Mahalanobis
        m = m.clamp_min(0).sqrt().t()
        return m.reshape(images.shape[0], *self.grid), None

    def state(self):
        return {"mean": self.mean, "inv_cov": self.inv_cov, "channel_idx": self.channel_idx,
                "grid": self.grid}

    def load_state(self, state):
        self.mean, self.inv_cov = state["mean"], state["inv_cov"]
        self.channel_idx, self.grid = state["channel_idx"], tuple(state["grid"])
