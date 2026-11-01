import torch

from .padim import PaDiM
from .patchcore import PatchCore
from .stfpm import STFPM

MODELS = {"padim": PaDiM, "patchcore": PatchCore, "stfpm": STFPM}


def build_model(name: str, cfg: dict):
    if name not in MODELS:
        raise ValueError(f"Unknown model {name}; choose from {list(MODELS)}")
    torch.manual_seed(cfg["data"]["seed"])  # identical construction in training and in the app
    return MODELS[name](cfg["models"][name], cfg["data"]["image_size"],
                        cfg["postprocess"]["gaussian_sigma"], seed=cfg["data"]["seed"])
