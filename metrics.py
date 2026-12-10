"""Evaluation metrics for RGB float tensors in [0, 1].
Returns PSNR (dB) score, SSIM score and AlexNet LPIPS score.
SSIM uses the torchmetrics default 11x11 Gaussian window (sigma 1.5)
"""

from functools import lru_cache

import torch
from torchmetrics.functional.image import peak_signal_noise_ratio
from torchmetrics.functional.image import structural_similarity_index_measure


@lru_cache(maxsize=1)
def _lpips_model():
    # Instantiated only during evaluation
    from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

    return LearnedPerceptualImagePatchSimilarity(
        net_type="alex", normalize=True
    ).eval()

# Scores [3, H, W] tensors
@torch.inference_mode()
def evaluate(pred, target, *, include_lpips=True):
    if pred.shape != target.shape:
        raise ValueError(f"Prediction {tuple(pred.shape)} != target {tuple(target.shape)}")
    if pred.ndim != 3 or pred.shape[0] != 3:
        raise ValueError("Expected RGB tensors with shape [3, H, W]")
    if not torch.isfinite(pred).all() or not torch.isfinite(target).all():
        raise ValueError("Prediction and target must contain only finite values")
    if pred.min() < 0 or pred.max() > 1 or target.min() < 0 or target.max() > 1:
        raise ValueError("Expected image values in [0, 1]")

    pred = pred.unsqueeze(0).cpu()
    target = target.unsqueeze(0).cpu()
    result = {
        "psnr": peak_signal_noise_ratio(pred, target, data_range=1.0).item(),
        "ssim": structural_similarity_index_measure(
            pred, target, data_range=1.0
        ).item(),
    }
    if include_lpips:
        if min(pred.shape[-2:]) < 32:
            raise ValueError("LPIPS (AlexNet) needs images at least 32 pixels wide/high")
        result["lpips"] = _lpips_model()(pred, target).item()
    return result
