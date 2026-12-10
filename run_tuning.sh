#!/usr/bin/env bash
# This script runs tuning for the noise experiments: DIP and INR on 5 training images
# This script should be run from the project root: bash run_tuning.sh

set -e

OUT=outputs/tuning/noise
mkdir -p $OUT
COMMON="--split train --limit 5 --crop-size 64 --outputs-dir $OUT"

run() {
    name=$1; shift
    if [ -d "$OUT/$name" ]; then
        echo "== $name already exists, skipping"
        return
    fi
    echo "== $name started $(date +%H:%M)"
    python run.py "$@" $COMMON --run-name "$name"
}

# DIP
run dip_noise0.1  --method dip --noise-sigma 0.1  --dip-steps 1100 --dip-channels 128 --log-every 5  --save-every 50
run dip_noise0.05 --method dip --noise-sigma 0.05 --dip-steps 1600 --dip-channels 128 --log-every 5  --save-every 50
run dip_noise0.02 --method dip --noise-sigma 0.02 --dip-steps 3100 --dip-channels 128 --log-every 10 --save-every 50

# INR
for noise in 0.1 0.05 0.02; do
    run inr_noise$noise --method inr --noise-sigma $noise --inr-steps 800 --log-every 2 --save-every 50
done

python peak_steps.py $OUT/dip_noise* $OUT/inr_noise* | tee outputs/tuning/peaks_noise.txt