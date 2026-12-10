"""LapSRN super-resolution (Lai et al., 2017) with weights trained by train_lapsrn.py."""

import torch

from methods.lapsrn_models.model import LapSRN

_models = {}  # ensures each checkpoint is loaded once per run


def load_model(checkpoint, device):
    """Rebuilds LapSRN from a train_lapsrn.py checkpoint and load its weights."""
    saved = torch.load(checkpoint, map_location="cpu")
    model = LapSRN(**saved["config"])
    model.load_state_dict(saved["model"])
    return model.to(device).eval()


@torch.no_grad()
def predict(lr, *, scale, checkpoint, device):
    """Upscales an RGB [3, h, w] float image and returns SR [3, h*scale, w*scale] on the CPU."""
    key = (str(checkpoint), device)
    if key not in _models:
        _models[key] = load_model(checkpoint, device)
    model = _models[key]
    if model.scale != scale:
        raise ValueError(f"{checkpoint} is a x{model.scale} model but --scale is {scale}")
    sr = model(lr.unsqueeze(0).to(device))[-1]
    return sr.squeeze(0).clamp(0, 1).cpu()
