"""Interpolation baseline (not one of the two required coursework methods)."""

import torch
import torch.nn.functional as F


@torch.no_grad()
def predict(lr, *, scale):
    """Upscale an RGB [3, H, W] float image by scale."""
    sr = F.interpolate(
        lr.unsqueeze(0), scale_factor=scale, mode="bicubic", align_corners=False
    )
    return sr.squeeze(0).clamp(0, 1).cpu()