"""Finds the step where PSNR peaks for each tuning run."""

import sys
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def read_psnr(folder):
    events = EventAccumulator(str(folder), size_guidance={"scalars": 0})
    events.Reload()
    return {e.step: e.value for e in events.Scalars("metrics/psnr")}


for run in sys.argv[1:]:
    run = Path(run)
    curves = {}
    for folder in sorted(run.glob("tensorboard/*/metrics_psnr_*")):
        if "Bicubic" not in folder.name:
            curves[folder.parent.name] = read_psnr(folder)

    # calculates the peak of the mean curve
    steps = sorted(set.intersection(*[set(c) for c in curves.values()]))
    mean_curve = {s: sum(c[s] for c in curves.values()) / len(curves) for s in steps}
    best = max(mean_curve, key=mean_curve.get)

    # calculates each image's own peak, and their average
    own_peaks = {img: max(c, key=c.get) for img, c in curves.items()}
    avg_own = sum(own_peaks.values()) / len(own_peaks)

    print(f"{run.name}: peak of mean curve at step {best} ({mean_curve[best]:.2f} dB), "
          f"mean of own peaks = {avg_own:.0f}")
    for img, s in own_peaks.items():
        print(f"  {img}: peak at step {s} ({curves[img][s]:.2f} dB)")