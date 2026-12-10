"""Run an SR method on low resolution images and save their PNG predictions."""

import argparse
import csv
import json
from pathlib import Path
from contextlib import nullcontext

from PIL import Image
import torch
from torchvision.transforms.functional import to_pil_image, to_tensor
from torchvision.utils import save_image
from torch.utils.tensorboard import SummaryWriter

from dataset import DIV2KDataset
from methods import bicubic, dip, inr, lapsrn


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=["bicubic", "dip", "inr", "lapsrn"], required=True)
    parser.add_argument("--scale", type=int, choices=[8, 16], default=8)
    parser.add_argument("--noise-sigma", type=float, default=0.0, help="Gaussian noise std in image units [0, 1]")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=None, help="Only process the first N images")
    parser.add_argument("--split", choices=["train", "valid"], default="valid")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--lr-dir", type=Path, default=None)
    parser.add_argument("--hr-dir", type=Path, default=None)
    parser.add_argument("--outputs-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    parser.add_argument("--dip-steps", type=int, default=4000)
    parser.add_argument("--dip-lr", type=float, default=0.01)
    parser.add_argument("--dip-channels", type=int, default=128)
    parser.add_argument("--save-every", type=int, default=0,help="Save intermediate DIP/INR image every N steps (0 disables)")
    parser.add_argument("--log-every",type=int,default=0,help="Log DIP/INR metrics every N steps (0 disables TensorBoard)")
    parser.add_argument("--crop-size", type=int, default=None, help="Centre crops LR to NxN pixels and HR to the matching region")
    parser.add_argument("--inr-steps", type=int, default=1000)
    parser.add_argument("--inr-lr", type=float, default=1e-4)
    parser.add_argument("--inr-hidden-features", type=int, default=256)
    parser.add_argument("--inr-hidden-layers", type=int, default=3)
    parser.add_argument("--inr-batch-size", type=int, default=8192, help="LR pixels, all will be selected if img is small")
    parser.add_argument("--lapsrn-checkpoint", type=Path, default=None, help="Trained LapSRN weights (default: best_checkpoints/lapsrn_x{scale}.pt)")
    return parser.parse_args()

def choose_device(requested):
    if requested != "auto":
        if requested == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA requested but not available")
        if requested == "mps" and not torch.backends.mps.is_available():
            raise ValueError("MPS requested but not available")
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def prepare_lr(lr_x8, scale, noise_sigma, seed, image_id):
    """For x16, halves the existing x8 LR; then adds reproducible Gaussian noise."""
    if scale == 16:
        _, h, w = lr_x8.shape
        if h < 2 or w < 2:
            raise ValueError("Input is too small for another 2x downscale")
        # trims to an even size so the 2x shrinking is exact and stays aligned with HR.
        lr_x8 = lr_x8[:, :h - h % 2, :w - w % 2]
        # PIL bicubic downsampling, consistently applied to all methods.
        pil = to_pil_image(lr_x8)
        lr = to_tensor(pil.resize((w // 2, h // 2), Image.Resampling.BICUBIC))
    else:
        lr = lr_x8
    if noise_sigma:
        generator = torch.Generator().manual_seed(seed + int(image_id)) # to introduce consistent noise variability
        lr = (lr + noise_sigma * torch.randn(lr.shape, generator=generator)).clamp(0, 1)
    return lr

def center_crop_pair(lr, hr, crop_size, scale):
    # Centre crops LR to crop_size x crop_size and cuts out the matching HR region.
    _, h, w = lr.shape
    if crop_size <= 0 or crop_size > min(h, w):
        raise ValueError(f"Invalid crop size {crop_size} for LR image {h}x{w}")

    top = (h - crop_size) // 2
    left = (w - crop_size) // 2
    lr = lr[:, top:top + crop_size, left:left + crop_size]

    # HR coordinates follow from the LR ones (top-left aligned scaling).
    hr_top, hr_left, hr_size = top * scale, left * scale, crop_size * scale
    if hr_top + hr_size > hr.shape[-2] or hr_left + hr_size > hr.shape[-1]:
        raise ValueError("Corresponding HR crop exceeds image bounds")
    hr = hr[:, hr_top:hr_top + hr_size, hr_left:hr_left + hr_size]
    return lr, hr, hr_top, hr_left


def main():
    args = parse_args()
    if not 0 <= args.noise_sigma <= 1:
        raise ValueError("--noise-sigma must be between 0 and 1")
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be positive")

    lr_dir = args.lr_dir or args.data_dir / f"DIV2K_{args.split}_LR_x8"
    hr_dir = args.hr_dir or args.data_dir / f"DIV2K_{args.split}_HR"
    dataset = DIV2KDataset(lr_dir, hr_dir)
    device = choose_device(args.device) if args.method in ("dip","inr", "lapsrn") else "cpu"
    lapsrn_checkpoint = args.lapsrn_checkpoint or Path(f"best_checkpoints/lapsrn_x{args.scale}.pt")

    name = args.run_name or (
        f"{args.method}_x{args.scale}_noise{args.noise_sigma:g}_seed{args.seed}"
    )
    run_dir = args.outputs_dir / name
    if run_dir.exists():
        raise FileExistsError(f"{run_dir} already exists. Use another --run-name.")
    predictions_dir = run_dir / "predictions"
    predictions_dir.mkdir(parents=True)

    config = {
        "method": args.method, "scale": args.scale, "noise_sigma": args.noise_sigma,
        "seed": args.seed, "limit": args.limit, "split": args.split,
        "lr_dir": str(lr_dir), "hr_dir": str(hr_dir), "device": device,
        "dip_steps": args.dip_steps, "dip_lr": args.dip_lr,
        "dip_channels": args.dip_channels,
        "log_every": args.log_every,
        "inr_steps": args.inr_steps, "inr_lr": args.inr_lr,
        "inr_hidden_features": args.inr_hidden_features,
        "inr_hidden_layers": args.inr_hidden_layers,
        "inr_batch_size": args.inr_batch_size,
        "lapsrn_checkpoint": str(lapsrn_checkpoint) if args.method == "lapsrn" else None,
        "crop_size": args.crop_size,
        "alignment": "top-left crop of prediction/HR to common size; with crop_size, HR region offset recorded as hr_top/hr_left",
        "predictions_format": "8-bit RGB PNG",
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    total = min(len(dataset), args.limit) if args.limit else len(dataset)

    with (run_dir / "manifest.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=[
            "image_id", "pred_filename", "hr_filename", "width", "height", "hr_top", "hr_left",
        ])
        writer.writeheader()
        for idx in range(total):
            image_id, lr_x8, hr = dataset[idx]
            lr = prepare_lr(lr_x8, args.scale, args.noise_sigma, args.seed, image_id)
            # apply the crop
            hr_top = hr_left = 0
            if args.crop_size is not None:
                lr, hr, hr_top, hr_left = center_crop_pair(lr, hr, args.crop_size, args.scale)
            # choose method for SR
            if args.method == "bicubic":
                sr = bicubic.predict(lr, scale=args.scale)
            elif args.method == "lapsrn":
                # one fwd pass per image
                sr = lapsrn.predict(lr, scale=args.scale, checkpoint=lapsrn_checkpoint, device=device)
            else:
                # create TensorBoard writer
                with (
                    SummaryWriter(
                        log_dir=str(run_dir / "tensorboard" / image_id)
                    )
                    if args.log_every > 0 else nullcontext()
                ) as tb_writer:
                    if args.method == "inr":
                        sr = inr.predict(
                            lr, scale=args.scale, steps=args.inr_steps,
                            learning_rate=args.inr_lr, device=device,
                            seed=args.seed + int(image_id),
                            hidden_features=args.inr_hidden_features,
                            hidden_layers=args.inr_hidden_layers,
                            batch_size=args.inr_batch_size,
                            save_dir=run_dir / "intermediates" / image_id,
                            save_every=args.save_every,
                            writer=tb_writer, hr=hr, log_every=args.log_every,
                        )

                    else:
                        sr = dip.predict(
                            lr, scale=args.scale, steps=args.dip_steps,
                            learning_rate=args.dip_lr, channels=args.dip_channels,
                            device=device, seed=args.seed + int(image_id),
                            save_dir=run_dir / "intermediates" / image_id,
                            save_every=args.save_every,
                            writer=tb_writer,
                            hr=hr,
                            log_every=args.log_every,
                        )

            # Verifies scaling
            expected_h, expected_w = lr.shape[-2] * args.scale, lr.shape[-1] * args.scale
            if tuple(sr.shape) != (3, expected_h, expected_w):
                raise ValueError(f"{image_id}: expected (3, {expected_h}, {expected_w}), got {tuple(sr.shape)}")
            hr_h, hr_w = hr.shape[-2:]
            if abs(hr_h - expected_h) >= args.scale or abs(hr_w - expected_w) >= args.scale:
                raise ValueError(
                    f"{image_id}: unexpected HR {hr_w}x{hr_h} vs predicted "
                    f"{expected_w}x{expected_h}. Check that the datasets match."
                )
            
            # Defines explicit alignment between images
            height, width = min(hr_h, expected_h), min(hr_w, expected_w)
            sr = sr[:, :height, :width]
            filename = f"{image_id}.png"
            save_image(sr, predictions_dir / filename)
            writer.writerow({
                "image_id": image_id, "pred_filename": filename,
                "hr_filename": f"{image_id}.png", "width": width, "height": height,
                "hr_top": hr_top, "hr_left": hr_left,
            })
            file.flush()
            print(f"[{idx + 1}/{total}] saved {filename} ({width}x{height})", flush=True)

    print(f"Done. Evaluate with: python evaluate.py --run {run_dir}")


if __name__ == "__main__":
    main()
