"""Pretrained CNN feature extraction shared by all three methods."""
from __future__ import annotations

import os
import warnings

import torch
import torch.nn as nn
import torchvision.models as tvm

_WEIGHTS = {
    "resnet18": ("resnet18", "ResNet18_Weights"),
    "wide_resnet50_2": ("wide_resnet50_2", "Wide_ResNet50_2_Weights"),
}

LAYER_CHANNELS = {
    "resnet18": {"layer1": 64, "layer2": 128, "layer3": 256, "layer4": 512},
    "wide_resnet50_2": {"layer1": 256, "layer2": 512, "layer3": 1024, "layer4": 2048},
}


def build_backbone(name: str, pretrained: bool = True) -> nn.Module:
    """Return a torchvision ResNet. ImageNet V1 weights match the original papers.

    Setting the environment variable FYP_NO_PRETRAINED=1 uses random weights; this
    exists ONLY for offline smoke tests and must never be used for reported results.
    """
    if name not in _WEIGHTS:
        raise ValueError(f"Unsupported backbone {name}; choose from {list(_WEIGHTS)}")
    fn_name, weights_enum = _WEIGHTS[name]
    if os.environ.get("FYP_NO_PRETRAINED") == "1":
        pretrained = False
        warnings.warn("FYP_NO_PRETRAINED=1: using RANDOM backbone weights (smoke test only).")
    weights = getattr(tvm, weights_enum).IMAGENET1K_V1 if pretrained else None
    return getattr(tvm, fn_name)(weights=weights)


class FeatureExtractor(nn.Module):
    """Runs a ResNet up to the deepest requested layer and returns the requested maps."""

    def __init__(self, backbone: str, layers: list[str], pretrained: bool = True,
                 trainable: bool = False):
        super().__init__()
        net = build_backbone(backbone, pretrained)
        self.layers = list(layers)
        order = ["layer1", "layer2", "layer3", "layer4"]
        last = max(order.index(l) for l in self.layers)
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        self.blocks = nn.ModuleDict({n: getattr(net, n) for n in order[: last + 1]})
        self.channels = [LAYER_CHANNELS[backbone][l] for l in self.layers]
        if not trainable:
            for p in self.parameters():
                p.requires_grad_(False)
            self.eval()

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        out = {}
        x = self.stem(x)
        for name, block in self.blocks.items():
            x = block(x)
            if name in self.layers:
                out[name] = x
        return out
