"""SIREN super-resolution, adapted from the COMSM0160 Lab 7 implementation (Sitzmann et al., 2020)."""

from pathlib import Path

import torch
import torch.nn.functional as F
from torchvision.utils import save_image

from methods import bicubic
from methods.inr_models.siren import Siren
from metrics import evaluate


def coordinate_grid(height, width, device):
    """Pixel-centre coordinates, flattened [H*W, 2]; with longer side spanning [-1,1] such that LR and HR grids line up.SIREN output [H*W, 3] in [-1, 1] -> image [3, H, W] in [0, 1]."""
    size = max(height, width)
    y = ((torch.arange(height, device=device) + 0.5) - height / 2) / size * 2
    x = ((torch.arange(width, device=device) + 0.5) - width / 2) / size * 2
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    return torch.stack((yy, xx), dim=-1).reshape(-1, 2)


def to_image(values, height, width):
    """SIREN output [H*W, 3] in [-1, 1] -> image [3, H, W] in [0, 1]."""
    return (values.reshape(height, width, 3).permute(2, 0, 1) + 1) / 2


@torch.no_grad()
def render(net, height, width, device, chunk_size=32768):
    """Queries the SIREN on a full grid in chunks and returns [3, H, W] in [0, 1] on the CPU."""
    coords = coordinate_grid(height, width, device)
    values = torch.cat([net(chunk).cpu() for chunk in coords.split(chunk_size)])
    return to_image(values, height, width).clamp(0, 1)


def predict(lr, *, scale, steps, learning_rate, device, seed,
            hidden_features=256, hidden_layers=3,
            batch_size=8192, chunk_size=32768,
            save_dir=None, save_every=0,
            writer=None, hr=None, log_every=20):
    """Fits a SIREN to one LR image [3, h, w] and returns SR [3, h*scale, w*scale]."""
    if steps <= 0 or batch_size <= 0 or chunk_size <= 0:
        raise ValueError("steps, batch_size and chunk_size must be positive")

    torch.manual_seed(seed)
    lr = lr.to(device)
    _, h, w = lr.shape
    out_h, out_w = h * scale, w * scale

    net = Siren(
        in_features=2, out_features=3,
        hidden_features=hidden_features, hidden_layers=hidden_layers,
    ).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=learning_rate)

    # Training pairs LR pixel coordinates -> RGB values, scaled to [-1, 1].
    lr_coords = coordinate_grid(h, w, device)
    lr_pixels = lr.permute(1, 2, 0).reshape(-1, 3) * 2 - 1  # range [-1, 1]

    # Bicubic baseline for the TensorBoard metrics.
    if writer is not None and hr is not None:
        baseline = bicubic.predict(lr.cpu(), scale=scale)
        bh, bw = min(baseline.shape[-2], hr.shape[-2]), min(baseline.shape[-1], hr.shape[-1])
        baseline_scores = evaluate(baseline[:, :bh, :bw], hr[:, :bh, :bw], include_lpips=True)

    if save_dir is not None and save_every > 0:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

    for step in range(steps):
        optimizer.zero_grad()

        if len(lr_coords) <= batch_size:
            batch_coords, batch_pixels = lr_coords, lr_pixels
        else:
            idx = torch.randint(len(lr_coords), (batch_size,), device=device)
            batch_coords, batch_pixels = lr_coords[idx], lr_pixels[idx]
        loss = F.mse_loss(net(batch_coords), batch_pixels) / 4          # [-1,1] MSE -> [0,1] MSE

        loss.backward()
        optimizer.step()

        should_save = save_dir is not None and save_every > 0 and (step + 1) % save_every == 0
        should_log = (
            writer is not None and log_every > 0
            and ((step + 1) % log_every == 0 or step + 1 == steps)
        )

        if should_save or should_log:
            snapshot = render(net, out_h, out_w, device, chunk_size)

            if should_save:
                save_image(snapshot, save_dir / f"step_{step + 1:04d}.png")

            if should_log:
                writer.add_scalar("loss/lr_mse", loss.item(), step + 1)
                if hr is not None:
                    sh, sw = min(snapshot.shape[-2], hr.shape[-2]), min(snapshot.shape[-1], hr.shape[-1])
                    scores = evaluate(snapshot[:, :sh, :sw], hr[:, :sh, :sw], include_lpips=True)
                    for name, value in scores.items():
                        writer.add_scalars(
                            f"metrics/{name}",
                            {"INR": value, "Bicubic": baseline_scores[name]},
                            step + 1,
                        )

        if (step + 1) % 100 == 0 or step + 1 == steps:
            print(f"  INR step {step + 1}/{steps}: LR MSE={loss.item():.6f}", flush=True)
            if not torch.isfinite(loss):
                        raise RuntimeError(f"INR loss became non-finite at step {step}")

    return render(net, out_h, out_w, device, chunk_size)