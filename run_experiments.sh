#!/usr/bin/env bash
# This script runs the experiments: bicubic, DIP, INR and LapSRN on the first N DIV2K validation images.
# This script should be run from the project root: bash run_experiments.sh

set -e

N=20
OUT=outputs/experiments
LOG=50
SAVE=100
NOISE_LOG=10
NOISE_SAVE=50

DIP_T_002=1500
DIP_T_005=605
DIP_T_01=290
INR_T_002=218
INR_T_005=100
INR_T_01=52

for v in DIP_T_002 DIP_T_005 DIP_T_01 INR_T_002 INR_T_005 INR_T_01; do
    if [ -z "${!v}" ]; then
        echo "Set $v at the top of this script (from outputs/tuning/peaks_noise.txt)"
        exit 1
    fi
done

run() {
    dir=$1; shift
    if [ -f "$OUT/$dir/summary.json" ]; then
        echo "== $dir done, skipping"
        return
    fi
    if [ -d "$OUT/$dir" ]; then
        if [ -f "$OUT/$dir/manifest.csv" ] && [ "$(wc -l < "$OUT/$dir/manifest.csv")" -eq $((N + 1)) ]; then
            echo "== $dir predictions done, evaluating"
            python evaluate.py --run "$OUT/$dir"
            return
        fi
        echo "== $OUT/$dir is unfinished: delete it and start the script again"
        exit 1
    fi
    echo "== $dir started $(date +%H:%M)"
    python run.py "$@" --limit $N --outputs-dir "$OUT/$(dirname "$dir")" --run-name "$(basename "$dir")"
    python evaluate.py --run "$OUT/$dir"
}

# 1. x8 super-resolution (64x64 LR crop -> 512x512)
run x8_sr/bicubic --method bicubic --crop-size 64
run x8_sr/lapsrn  --method lapsrn  --crop-size 64 --lapsrn-checkpoint best_checkpoints/lapsrn_x8.pt
run x8_sr/inr     --method inr     --crop-size 64 --inr-steps 1000 --log-every $LOG --save-every $SAVE
run x8_sr/dip     --method dip     --crop-size 64 --dip-steps 4000 --dip-channels 128 --log-every $LOG --save-every $SAVE

# 2. x8 super-resolution with noise
for noise in 0.02 0.05 0.1; do
    run x8_noise_sr/bicubic_noise$noise --method bicubic --crop-size 64 --noise-sigma $noise
    run x8_noise_sr/lapsrn_noise$noise  --method lapsrn  --crop-size 64 --noise-sigma $noise --lapsrn-checkpoint best_checkpoints/lapsrn_x8.pt
done
run x8_noise_sr/inr_noise0.02 --method inr --crop-size 64 --noise-sigma 0.02 --inr-steps $INR_T_002 --log-every $NOISE_LOG --save-every $NOISE_SAVE
run x8_noise_sr/inr_noise0.05 --method inr --crop-size 64 --noise-sigma 0.05 --inr-steps $INR_T_005 --log-every $NOISE_LOG --save-every $NOISE_SAVE
run x8_noise_sr/inr_noise0.1  --method inr --crop-size 64 --noise-sigma 0.1  --inr-steps $INR_T_01  --log-every $NOISE_LOG --save-every $NOISE_SAVE
run x8_noise_sr/dip_noise0.02 --method dip --crop-size 64 --noise-sigma 0.02 --dip-steps $DIP_T_002 --dip-channels 128 --log-every $NOISE_LOG --save-every $NOISE_SAVE
run x8_noise_sr/dip_noise0.05 --method dip --crop-size 64 --noise-sigma 0.05 --dip-steps $DIP_T_005 --dip-channels 128 --log-every $NOISE_LOG --save-every $NOISE_SAVE
run x8_noise_sr/dip_noise0.1  --method dip --crop-size 64 --noise-sigma 0.1  --dip-steps $DIP_T_01  --dip-channels 128 --log-every $NOISE_LOG --save-every $NOISE_SAVE

# 3. x16 super-resolution (32x32 LR crop -> the same 512x512 area)
run x16_sr/bicubic --method bicubic --scale 16 --crop-size 32
run x16_sr/lapsrn  --method lapsrn  --scale 16 --crop-size 32 --lapsrn-checkpoint best_checkpoints/lapsrn_x16.pt
run x16_sr/inr     --method inr     --scale 16 --crop-size 32 --inr-steps 1000 --log-every $LOG --save-every $SAVE
run x16_sr/dip     --method dip     --scale 16 --crop-size 32 --dip-steps 4000 --dip-channels 128 --log-every $LOG --save-every $SAVE

echo "All experiments finished $(date +%H:%M)."
