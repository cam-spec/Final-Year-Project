"""Common interface for the three anomaly detectors."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def gaussian_blur(maps: torch.Tensor, sigma: float) -> torch.Tensor:
    """Blur (B, H, W) anomaly maps with a separable Gaussian kernel."""
    if sigma <= 0:
        return maps
    radius = int(math.ceil(4 * sigma))
    xs = torch.arange(-radius, radius + 1, dtype=maps.dtype)
    k = torch.exp(-(xs ** 2) / (2 * sigma ** 2))
    k = (k / k.sum()).to(maps.device)
    x = maps.unsqueeze(1)
    x = F.conv2d(F.pad(x, (radius, radius, 0, 0), mode="reflect"), k.view(1, 1, 1, -1))
    x = F.conv2d(F.pad(x, (0, 0, radius, radius), mode="reflect"), k.view(1, 1, -1, 1))
    return x.squeeze(1)


class AnomalyModel:
    """fit() on normal images only; predict() returns (image_scores, pixel_maps)."""

    name = "base"

    def __init__(self, cfg: dict, image_size: int, sigma: float):
        self.cfg = cfg
        self.image_size = image_size
        self.sigma = sigma

    def fit(self, train_loader, val_loader=None) -> dict:  # returns fit info for logging
        raise NotImplementedError

    @torch.no_grad()
    def raw_maps(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return low-resolution maps (B, h, w) and optional image scores."""
        raise NotImplementedError

    @torch.no_grad()
    def predict(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        maps, scores = self.raw_maps(images)
        maps = F.interpolate(maps.unsqueeze(1), size=(self.image_size, self.image_size),
                             mode="bilinear", align_corners=False).squeeze(1)
        maps = gaussian_blur(maps, self.sigma)
        if scores is None:
            scores = maps.flatten(1).max(dim=1).values
        return scores, maps

    # ---- persistence
    def state(self) -> dict:
        raise NotImplementedError

    def load_state(self, state: dict) -> None:
        raise NotImplementedError
