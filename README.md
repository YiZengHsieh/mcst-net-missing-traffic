# MCST-Net: Mask-Aware Conformal Spatio-Temporal Forecasting

Code for the IEEE Transactions on Intelligent Transportation Systems draft
"Mask-Aware Diffusion Forecasting With Split-Conformal Calibration for
Traffic Networks Under Sensor Missingness" (2026-12-17).

MCST-Net forecasts the next 12 steps (60 min) of every sensor from the
previous 12 steps when part of the input window is missing. It combines
(i) a mask-aware input (learnable fill + mask channel + time-since-last-
observation channel) with missingness augmentation during training,
(ii) two-hop diffusion convolution over a top-k correlation graph, and
(iii) a per-node GRU encoder with horizon-wise heads. Split-conformal
calibration on a held-out calibration split turns point forecasts into
90% prediction intervals with per-horizon widths.

## Data

Public benchmarks, first 3600 steps and 24 evenly spaced sensors each:
METR-LA (speed, https://github.com/liyaguang/DCRNN), PEMS-BAY (speed,
same source) and PEMS08 (flow, https://github.com/Davidham3/ASTGCN).
Place the raw files under the paths configured in `data.py`
(`DATA_ROOT`) or edit that constant.

## Run

```bash
pip install -r requirements.txt
OMP_NUM_THREADS=1 python train.py     # writes results/results.json|csv, pred_*.npz
python eval.py --fig-dir figs         # regenerates every paper figure
```

`train.py` trains MCST-Net, the w/o-graph and w/o-mask ablations, GRU-zero
and TCN-lite baselines, and evaluates Persistence, HistoricalAvg and Ridge
under clean, 20% random-missing and 20% block-missing test inputs.
CPU-only by design (`torch.set_num_threads(1)`), seed 42, 20 epochs.
