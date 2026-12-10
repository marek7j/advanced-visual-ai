"""Deep Image Prior for super-resolution (Ulyanov et al., 2018).

skip.py, common.py and downsampler.py come from the implementations in the
COMSM0160 Week 2 lab (originally from the official DIP repository).
"""

import math

import torch
import torch.nn.functional as F
from torchvision.utils import save_image
from pathlib import Path

from methods.dip_models.downsampler import Downsampler
from methods.dip_models.skip import skip

from methods import bicubic
from metrics import evaluate


# Fits a fresh network to one LR image [3, h, w]; returns SR [3, h*scale, w*scale].
def predict(lr, *, scale, steps, learning_rate, channels, device, seed,
            input_depth=32, reg_noise_std=0.05,save_dir=None, save_every=0, writer=None, hr=None, log_every=20):
    torch.manual_seed(seed)
    lr = lr.unsqueeze(0).to(device) # [1, 3, h, w]
    out_h, out_w = lr.shape[-2] * scale, lr.shape[-1] * scale

    # Skip net halves the size 5 times.
    net_h, net_w = math.ceil(out_h / 32) * 32, math.ceil(out_w / 32) * 32

    # Fixes random input z (uniform noise x 0.1).
    z = (torch.rand(1, input_depth, net_h, net_w) * 0.1).to(device)

    net = skip(
        input_depth, 3,
        num_channels_down=[channels] * 5,
        num_channels_up=[channels] * 5,
        num_channels_skip=[4] * 5,
        upsample_mode="bilinear",
        pad="reflection",
        act_fun="LeakyReLU",
        need_sigmoid=True,
        need_bias=True,
    ).to(device)

    # Forward model
    downsampler = Downsampler(
        n_planes=3, factor=scale, kernel_type="lanczos2", phase=0.5, preserve_size=True
    ).to(device).requires_grad_(False)


    optimizer = torch.optim.Adam(net.parameters(), lr=learning_rate)

    # Calculates bicubic baseline for reference in TensorBoard
    if writer is not None and hr is not None:
        baseline = bicubic.predict(lr.squeeze(0).cpu(), scale=scale)

        h = min(baseline.shape[-2], hr.shape[-2])
        w = min(baseline.shape[-1], hr.shape[-1])

        baseline_scores = evaluate(
            baseline[:, :h, :w],
            hr[:, :h, :w],
            include_lpips=True
        )

    if save_dir is not None and save_every > 0:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

    for step in range(steps):
        optimizer.zero_grad()
        # Does a fresh perturbation of z each step (regularisation)
        net_input = z + reg_noise_std * torch.randn_like(z) if reg_noise_std > 0 else z
        out = net(net_input)[..., :out_h, :out_w]
        loss = F.mse_loss(downsampler(out), lr) # compares in LR space
        loss.backward()
        optimizer.step()

        # saves and logs to TensorBoard
        should_save = (
            save_dir is not None
            and save_every > 0
            and (step + 1) % save_every == 0
        )

        should_log = (
            writer is not None
            and log_every > 0
            and (
                (step + 1) % log_every == 0
                or step + 1 == steps
            )
        )

        if should_save or should_log:
            with torch.no_grad():
                snapshot = net(z)[..., :out_h, :out_w]
                snapshot = snapshot.squeeze(0).clamp(0, 1).cpu()

            # Saves intermediate SR reconstruction
            if should_save:
                save_image(
                    snapshot,
                    save_dir / f"step_{step + 1:04d}.png"
                )

            # TensorBoard logging
            if should_log:
                writer.add_scalar(
                    "loss/lr_mse", loss.item(), step + 1
                )

                if hr is not None:
                    h = min(snapshot.shape[-2], hr.shape[-2])
                    w = min(snapshot.shape[-1], hr.shape[-1])

                    scores = evaluate(
                        snapshot[:, :h, :w],
                        hr[:, :h, :w],
                        include_lpips=True #lpips
                    )

                    for name, value in scores.items():
                        writer.add_scalars(
                            f"metrics/{name}",{"DIP": value,"Bicubic": baseline_scores[name]},step + 1
                        )

        if (step + 1) % 100 == 0 or step + 1 == steps:
            print(f"  DIP step {step + 1}/{steps}: LR MSE={loss.item():.6f}", flush=True)
            if not torch.isfinite(loss):
                        raise RuntimeError(f"DIP loss became non-finite at step {step}")

    # Final output from the unperturbed z.
    with torch.no_grad():
        out = net(z)[..., :out_h, :out_w]
    return out.squeeze(0).clamp(0, 1).cpu()