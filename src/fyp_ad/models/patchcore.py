"""PatchCore (Roth et al., 2022): memory bank of normal patch features + nearest neighbour.

Steps: locally-aware patch features (layer2 + layer3, 3x3 average pooling) ->
greedy k-centre coreset (selected in a random projection for speed) ->
patch score = distance to nearest memory feature; image score uses the paper's
neighbourhood re-weighting of the most anomalous patch.
"""
from __future__ import annotations

import time

import torch
import torch.nn.functional as F

from ..features import FeatureExtractor
from .base import AnomalyModel


class PatchCore(AnomalyModel):
    name = "patchcore"

    def __init__(self, cfg: dict, image_size: int, sigma: float, seed: int = 42):
        super().__init__(cfg, image_size, sigma)
        self.extractor = FeatureExtractor(cfg["backbone"], cfg["layers"])
        self.seed = seed
        self.memory = None
        self.grid = None

    def _patches(self, images: torch.Tensor) -> torch.Tensor:
        feats = self.extractor(images)
        maps = [F.avg_pool2d(feats[l], 3, 1, 1) for l in self.cfg["layers"]]
        size = maps[0].shape[-2:]
        maps = [m if m.shape[-2:] == size else
                F.interpolate(m, size=size, mode="bilinear", align_corners=False) for m in maps]
        x = torch.cat(maps, 1)                                      # (B, C, h, w)
        self.grid = tuple(size)
        x = x.permute(0, 2, 3, 1).reshape(-1, x.shape[1])          # (B*P, C)
        if x.shape[1] != self.cfg["feature_dim"]:
            x = F.adaptive_avg_pool1d(x.unsqueeze(1), self.cfg["feature_dim"]).squeeze(1)
        return x

    def _coreset(self, bank: torch.Tensor) -> torch.Tensor:
        n_total = bank.shape[0]
        n_select = max(1, int(n_total * self.cfg["coreset_ratio"]))
        g = torch.Generator().manual_seed(self.seed)
        proj = torch.randn(bank.shape[1], self.cfg["projection_dim"], generator=g)
        chunks = [bank[i:i + 65536].float() @ proj for i in range(0, n_total, 65536)]
        z = torch.cat(chunks)                                       # (N, k) float32
        z_sq = (z * z).sum(1)
        selected = [int(torch.randint(n_total, (1,), generator=g))]
        c = z[selected[0]]
        min_d = (z_sq - 2 * (z @ c) + (c * c).sum()).clamp_min(0)
        for _ in range(n_select - 1):
            idx = int(torch.argmax(min_d))
            selected.append(idx)
            c = z[idx]
            torch.minimum(min_d, (z_sq - 2 * (z @ c) + (c * c).sum()).clamp_min(0), out=min_d)
        return torch.tensor(selected)

    @torch.no_grad()
    def fit(self, train_loader, val_loader=None) -> dict:
        t0 = time.perf_counter()
        dtype = torch.float16 if self.cfg.get("store_fp16", True) else torch.float32
        parts, n = [], 0
        for batch in train_loader:
            parts.append(self._patches(batch["image"]).to(dtype))
            n += batch["image"].shape[0]
        bank = torch.cat(parts)
        del parts
        t1 = time.perf_counter()
        idx = self._coreset(bank)
        self.memory = bank[idx].float().contiguous()
        del bank
        return {"n_train_images": n, "patch_grid": list(self.grid),
                "n_patches_before_coreset": int(n * self.grid[0] * self.grid[1]),
                "memory_bank_size": int(self.memory.shape[0]),
                "feature_extraction_seconds": t1 - t0,
                "coreset_seconds": time.perf_counter() - t1,
                "fit_seconds": time.perf_counter() - t0}

    def _nearest(self, x: torch.Tensor, chunk: int = 4096):
        dists, idxs = [], []
        for i in range(0, x.shape[0], chunk):
            d = torch.cdist(x[i:i + chunk], self.memory)
            v, j = d.min(dim=1)
            dists.append(v)
            idxs.append(j)
        return torch.cat(dists), torch.cat(idxs)

    @torch.no_grad()
    def raw_maps(self, images):
        b = images.shape[0]
        x = self._patches(images)
        d, j = self._nearest(x)
        p = self.grid[0] * self.grid[1]
        patch_scores = d.view(b, p)
        x = x.view(b, p, -1)
        j = j.view(b, p)
        k = min(self.cfg["num_neighbors"], self.memory.shape[0])
        img_scores = []
        for i in range(b):
            top = int(torch.argmax(patch_scores[i]))
            s_star = patch_scores[i, top]
            m_test = x[i, top]
            m_star = self.memory[j[i, top]]
            nb = torch.cdist(m_star[None], self.memory)[0].topk(k, largest=False).indices
            dist_nb = torch.cdist(m_test[None], self.memory[nb])[0]
            w = 1 - torch.softmax(dist_nb, dim=0)[0]
            img_scores.append(w * s_star)
        return patch_scores.view(b, *self.grid), torch.stack(img_scores)

    def state(self):
        return {"memory": self.memory, "grid": self.grid}

    def load_state(self, state):
        self.memory, self.grid = state["memory"], tuple(state["grid"])
