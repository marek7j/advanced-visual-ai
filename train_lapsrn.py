"""Trains LapSRN (Lai et al., 2017) on DIV2K x8, x16."""

import argparse
import random
import time
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter

from dataset import DIV2KDataset
from methods import bicubic
from methods.lapsrn_models.model import LapSRN, lapsrn_loss
from metrics import evaluate
from run import choose_device, prepare_lr


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scale", type=int, choices=[8, 16], default=8)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=None, help="Only load the first N training images")
    parser.add_argument("--holdout", type=int, default=10, help="Last N training images, used to choose the best checkpoint")
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--patch-size", type=int, default=16,help="LR patch size, where HR patch is patch_size * scale")
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--channels", type=int, default=64)
    parser.add_argument("--depth", type=int, default=5, help="Conv layers per pyramid level")
    parser.add_argument("--eval-every", type=int, default=1000)
    parser.add_argument("--init", type=Path, default=None, help="Checkpoint to start finetuning from")
    return parser.parse_args()


def to_uint8(image):
    """Changes Float [0, 1] to uint8 to save RAM."""
    return (image * 255).round().to(torch.uint8)


def load_pairs(dataset, scale, seed, limit=None):
    """Cleans LR/HR uint8 pairs and crops HR so its exactly scale x LR."""
    pairs = []
    total = min(len(dataset), limit) if limit else len(dataset)
    for idx in range(total):
        image_id, lr_x8, hr = dataset[idx]
        lr = prepare_lr(lr_x8, scale, 0.0, seed, image_id)  # clean input; x16 halves the x8 LR
        # Scale (rounding in DIV2K)
        h = min(lr.shape[-2], hr.shape[-2] // scale)
        w = min(lr.shape[-1], hr.shape[-1] // scale)
        pairs.append((to_uint8(lr[:, :h, :w]), to_uint8(hr[:, :h * scale, :w * scale])))
    return pairs


def random_batch(pairs, batch_size, patch_size, scale, rng):
    """Aligns random LR/HR patches with random flips and 90-degree rotations."""
    lr_patches, hr_patches = [], []
    for _ in range(batch_size):
        lr, hr = rng.choice(pairs)
        top = rng.randrange(lr.shape[-2] - patch_size + 1)
        left = rng.randrange(lr.shape[-1] - patch_size + 1)
        lr_patch = lr[:, top:top + patch_size, left:left + patch_size]
        hr_patch = hr[:, top * scale:(top + patch_size) * scale, left * scale:(left + patch_size) * scale]
        if rng.random() < 0.5:
            lr_patch, hr_patch = lr_patch.flip(-1), hr_patch.flip(-1)
        turns = rng.randrange(4)
        lr_patches.append(lr_patch.rot90(turns, (-2, -1)))
        hr_patches.append(hr_patch.rot90(turns, (-2, -1)))
    return torch.stack(lr_patches).float() / 255, torch.stack(hr_patches).float() / 255


def mean_scores(scores):
    return {name: sum(s[name] for s in scores) / len(scores) for name in scores[0]}


@torch.no_grad()
def holdout_scores(model, pairs, device):
    model.eval()
    scores = []
    for lr, hr in pairs:
        sr = model(lr.unsqueeze(0).float().div(255).to(device))[-1]
        scores.append(evaluate(sr.squeeze(0).clamp(0, 1).cpu(), hr.float() / 255, include_lpips=False))
    model.train()
    return mean_scores(scores)


def save_checkpoint(path, model, args, step, scores):
    torch.save({
        "model": model.state_dict(),
        "config": {"levels": model.num_levels, "channels": args.channels, "depth": args.depth},
        "scale": args.scale, "step": step, "holdout_scores": scores,
    }, path)


def main():
    args = parse_args()
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    device = choose_device(args.device)
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_path = args.checkpoint_dir / f"lapsrn_x{args.scale}.pt"
    last_path = args.checkpoint_dir / f"lapsrn_x{args.scale}_last.pt"

    start = time.time()
    dataset = DIV2KDataset(args.data_dir / "DIV2K_train_LR_x8", args.data_dir / "DIV2K_train_HR")
    pairs = load_pairs(dataset, args.scale, args.seed, args.limit)
    if not 0 < args.holdout < len(pairs):
        raise ValueError(f"--holdout must be between 1 and {len(pairs) - 1}")
    if min(min(lr.shape[-2:]) for lr, _ in pairs) < args.patch_size:
        raise ValueError(f"Some LR images are smaller than --patch-size {args.patch_size}")
    train_pairs, holdout_pairs = pairs[:-args.holdout], pairs[-args.holdout:]
    print(f"Loaded {len(train_pairs)} training + {len(holdout_pairs)} holdout images "
          f"in {time.time() - start:.0f}s, device={device}")

    baseline = mean_scores([
        evaluate(bicubic.predict(lr.float() / 255, scale=args.scale), hr.float() / 255, include_lpips=False)
        for lr, hr in holdout_pairs
    ])
    print(f"Bicubic on holdout: PSNR={baseline['psnr']:.2f} dB, SSIM={baseline['ssim']:.4f}")

    model = LapSRN(levels={8: 3, 16: 4}[args.scale], channels=args.channels, depth=args.depth).to(device)
    if args.init is not None:
        state = torch.load(args.init, map_location="cpu")["model"]
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(f"Initialised from {args.init}: {len(missing)} new tensors, {len(unexpected)} ignored")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

    # Creates new folder per run.
    log_dir = Path("logs") / "tensorboard" / f"lapsrn_x{args.scale}_{time.strftime('%Y%m%d-%H%M%S')}"
    writer = SummaryWriter(log_dir=str(log_dir))
    print(f"TensorBoard: tensorboard --logdir {log_dir.parent}")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=[args.steps // 2, args.steps * 3 // 4], gamma=0.5
    )

    scores = holdout_scores(model, holdout_pairs, device)
    for name in ("psnr", "ssim"):
        writer.add_scalars(f"holdout/{name}", {"LapSRN": scores[name], "Bicubic": baseline[name]}, 0)
    print(f"  holdout before training: PSNR={scores['psnr']:.2f} dB, SSIM={scores['ssim']:.4f}", flush=True)

    best_psnr, running_loss, last_time = float("-inf"), 0.0, time.time()
    for step in range(1, args.steps + 1):
        lr_batch, hr_batch = random_batch(train_pairs, args.batch_size, args.patch_size, args.scale, rng)
        loss = lapsrn_loss(model(lr_batch.to(device)), hr_batch.to(device))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        running_loss += loss.item()

        if step % 100 == 0:
            seconds_per_step = (time.time() - last_time) / 100
            eta_minutes = seconds_per_step * (args.steps - step) / 60
            memory = (f", MPS memory={torch.mps.driver_allocated_memory() / 2**30:.1f} GiB"
                      if device == "mps" else "")
            writer.add_scalar("loss/train", running_loss / 100, step)
            writer.add_scalar("learning_rate", scheduler.get_last_lr()[0], step)
            print(f"  LapSRN step {step}/{args.steps}: loss={running_loss / 100:.5f}, "
                  f"{seconds_per_step:.3f}s/step, ETA {eta_minutes:.0f} min{memory}", flush=True)
            running_loss, last_time = 0.0, time.time()

        if step % args.eval_every == 0 or step == args.steps:
            scores = holdout_scores(model, holdout_pairs, device)
            save_checkpoint(last_path, model, args, step, scores)
            for name in ("psnr", "ssim"):
                writer.add_scalars(f"holdout/{name}", {"LapSRN": scores[name], "Bicubic": baseline[name]}, step)
            if scores["psnr"] > best_psnr:
                best_psnr = scores["psnr"]
                save_checkpoint(best_path, model, args, step, scores)
            print(f"  holdout at step {step}: PSNR={scores['psnr']:.2f} dB, SSIM={scores['ssim']:.4f} "
                  f"(best PSNR {best_psnr:.2f} dB)", flush=True)
            last_time = time.time()

    writer.close()
    print(f"Run complete. Best holdout PSNR {best_psnr:.2f} dB saved to {best_path}")


if __name__ == "__main__":
    main()