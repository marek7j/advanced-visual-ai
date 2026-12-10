# Image Super-Resolution with DIP, SIREN and LapSRN

COMSM0160 Advanced Visual AI coursework. Compares Deep Image Prior, SIREN and LapSRN against a bicubic baseline for ×8 super-resolution on DIV2K, ×8 with added Gaussian noise, and ×16.

## Project structure
```
run.py               runs one method on the LR images and saves the predictions
evaluate.py          scores predictions against the HR images (PSNR, SSIM, LPIPS)
metrics.py           metric functions used by evaluate.py and during optimisation
dataset.py           loads paired DIV2K LR/HR images
train_lapsrn.py      trains LapSRN (x8, or x16 fine-tuned from x8)
peak_steps.py        finds the stopping point from tuning logs
run_tuning.sh        tunes DIP/SIREN stopping points under noise
run_experiments.sh   runs all experiments
methods/             bicubic.py, dip.py, inr.py, lapsrn.py
  dip_models/        skip network and downsampler (from the lab)
  inr_models/        SIREN network
  lapsrn_models/     LapSRN model and loss
best_checkpoints/    trained LapSRN weights (x8, x16) used in the experiments
outputs/             tuning and experiment results
logs/                LapSRN training logs (TensorBoard)
```

# Run Guide

Create an environment with Python 3.12 and install the dependencies:
```
conda create -n avai python=3.12 && conda activate avai
pip install -r requirements.txt
```

Download DIV2K (https://data.vision.ee.ethz.ch/cvl/DIV2K/) and unzip into `data/` in the project root:
`DIV2K_train_HR`, `DIV2K_train_LR_x8`, `DIV2K_valid_HR`, `DIV2K_valid_LR_x8`.

If the dataset is stored elsewhere, pass `--data-dir PATH` to `run.py` and `train_lapsrn.py`. The `run_tuning.sh` and `run_experiments.sh` scripts require the data in `data/` in the project root.

All commands are run from the project root and use seed = 42.

`run.py` applies one super-resolution method to the LR images and saves the predictions 

`evaluate.py` scores them against the HR images with PSNR, SSIM and LPIPS and stores the results in the outputs folder.

To run one method on a single image and evaluate it (method: `bicubic`, `dip`, `inr` or `lapsrn`):
```
python run.py --method dip --crop-size 64 --limit 1 --run-name dip_example
python evaluate.py --run outputs/dip_example
```

To train LapSRN x8 (trained weights are already provided in `best_checkpoints/`):
```
python train_lapsrn.py --scale 8 --steps 30000
```

To fine-tune LapSRN x16 from the x8 weights:
```
python train_lapsrn.py --scale 16 --steps 8000 --init checkpoints/lapsrn_x8.pt
```

To tune the DIP and SIREN stopping points under noise:
```
bash run_tuning.sh
```

To run all experiments (x8, x8 with noise, x16):
```
bash run_experiments.sh
```

Results of the conducted experiments are included in `outputs/experiments/` (per-image scores in `metrics.csv`, means in `summary.json`), with the full log in `run_experiments.log`. The scripts skip runs whose results already exist; delete a run's folder to run it again.
