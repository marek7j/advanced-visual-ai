"""Evaluate saved SR PNGs against corresponding ground-truth DIV2K HR images."""

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

from PIL import Image
from torchvision.transforms.functional import to_tensor

from metrics import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True,
                        help="Directory created by run.py")
    parser.add_argument("--hr-dir", type=Path, default=None,
                        help="Override saved HR directory")
    parser.add_argument("--skip-lpips", action="store_true",
                        help="Skip LPIPS (faster; for quick checks only)")
    args = parser.parse_args()

    config = json.loads((args.run / "config.json").read_text())
    hr_dir = args.hr_dir or Path(config["hr_dir"])
    with (args.run / "manifest.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError("Manifest is empty; no predictions to evaluate")

    score_names = ["psnr", "ssim"] + ([] if args.skip_lpips else ["lpips"])
    output_rows = []
    for row in rows:
        image_id = row["image_id"]
        pred_path = args.run / "predictions" / row["pred_filename"]
        hr_path = hr_dir / row["hr_filename"]
        with Image.open(pred_path) as image:
            pred = to_tensor(image.convert("RGB"))
        with Image.open(hr_path) as image:
            hr = to_tensor(image.convert("RGB"))

        height, width = int(row["height"]), int(row["width"])
        if tuple(pred.shape[-2:]) != (height, width):
            raise ValueError(f"{image_id}: saved prediction shape differs from manifest")

        # HR region the prediction covers is: (0,0), unless --crop-size was specified when running run.py 
        top, left = int(row.get("hr_top") or 0), int(row.get("hr_left") or 0)
        if hr.shape[-2] < top + height or hr.shape[-1] < left + width:
            raise ValueError(f"{image_id}: HR is too small for the stored prediction")
        target = hr[:, top:top + height, left:left + width]


        scores = evaluate(pred, target, include_lpips=not args.skip_lpips)
        output_rows.append({"image_id": image_id, **scores})
        print(f"{image_id}: " + ", ".join(f"{k}={v:.4f}" for k, v in scores.items()), flush=True)

    # Stores per image scores and the mean and standard deviation over all the images from a run.
    with (args.run / "metrics.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["image_id", *score_names])
        writer.writeheader()
        writer.writerows(output_rows)

    def json_safe(number):
        # Prevent JSON from storing infinite values.
        if math.isfinite(number):
            return number
        return "Infinity" if number == math.inf else (
            "-Infinity" if number == -math.inf else None
        )

    means = {}
    stds = {}
    for name in score_names:
        values = [r[name] for r in output_rows]
        means[name] = json_safe(statistics.fmean(values))
        stds[name] = (
            statistics.stdev(values) if len(values) > 1 and
            all(math.isfinite(v) for v in values)
            else (0.0 if len(values) == 1 else None)
        )

    summary = {"num_images": len(output_rows), "mean": means, "std": stds,
               "lpips_included": not args.skip_lpips}
    (args.run / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print("Mean metrics:", means)


if __name__ == "__main__":
    main()
