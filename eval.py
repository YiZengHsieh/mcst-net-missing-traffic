"""Regenerate every paper figure from results/results.json + pred_*.npz.

Figures (PDF + PNG, 50% display size in the paper):
  fig_training  : training MAE (normalized) curves, 3 datasets
  fig_horizon   : MAE per horizon (clean), full vs GRU-zero / TCN-lite
  fig_sens      : MAE vs random-missing rate (full model), 3 datasets
  fig_coverage  : conformal PICP / interval example with 90% band
  fig_scatter   : predicted vs observed scatter (full model, clean test)
  fig_forecast  : example 12-step forecasts for 2 sensors per dataset
  fig_panels    : 15-panel grid (5 forecast windows x 3 datasets)
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(__file__)
RES = os.path.join(HERE, "results")
DS = ["metrla", "pemsbay", "pems08"]
LBL = {"metrla": "METR-LA", "pemsbay": "PEMS-BAY", "pems08": "PEMS08"}


def save(fig, name, outdir):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(outdir, f"{name}.{ext}"), dpi=200,
                    bbox_inches="tight")
    plt.close(fig)


def main(outdir):
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(RES, "results.json")) as f:
        R = json.load(f)
    preds = {d: np.load(os.path.join(RES, f"pred_{d}.npz")) for d in DS}

    # training curves
    fig, axes = plt.subplots(1, 3, figsize=(9, 2.6), sharey=True)
    for ax, d in zip(axes, DS):
        with open(os.path.join(RES, f"history_{d}.json")) as f:
            H = json.load(f)
        for k, hist in H.items():
            ax.plot(hist, label=k, lw=1)
        ax.set_title(LBL[d]); ax.set_xlabel("epoch"); ax.grid(alpha=.3)
    axes[0].set_ylabel("train MAE (norm.)"); axes[0].legend(fontsize=6)
    save(fig, "fig_training", outdir)

    # horizon MAE
    fig, axes = plt.subplots(1, 3, figsize=(9, 2.6), sharey=True)
    for ax, d in zip(axes, DS):
        M = R["datasets"][d]["models"]
        for k in ("MCSTNet", "GRU-zero", "TCN-lite", "Ridge"):
            ax.plot(range(1, 13), M[k]["clean"]["MAE_per_horizon"], marker="o",
                    ms=3, label=k, lw=1)
        ax.set_title(LBL[d]); ax.set_xlabel("horizon (5 min)"); ax.grid(alpha=.3)
    axes[0].set_ylabel("MAE"); axes[0].legend(fontsize=6)
    save(fig, "fig_horizon", outdir)

    # sensitivity
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    for d in DS:
        S = R["datasets"][d]["sensitivity"]
        rates = [float(k) for k in S]
        ax.plot(rates, [S[str(r)]["MAE"] for r in rates], marker="o", label=LBL[d])
    ax.set_xlabel("random missing rate"); ax.set_ylabel("MAE (full model)")
    ax.grid(alpha=.3); ax.legend(fontsize=7)
    save(fig, "fig_sens", outdir)

    # coverage / interval example
    fig, axes = plt.subplots(1, 3, figsize=(9, 2.6), sharey=False)
    for ax, d in zip(axes, DS):
        P = preds[d]
        q = np.array(R["datasets"][d]["conformal"]["clean"]["q_per_horizon"])
        w, node = 0, 0
        ax.plot(range(1, 13), P["truth"][w, :, node], "k-o", ms=3, label="observed")
        ax.plot(range(1, 13), P["pred"][w, :, node], "b-o", ms=3, label="MCST-Net")
        ax.fill_between(range(1, 13), P["pred"][w, :, node] - q,
                        P["pred"][w, :, node] + q, alpha=.25, label="90% conformal")
        ax.set_title(f"{LBL[d]} PICP={R['datasets'][d]['conformal']['clean']['PICP90']*100:.1f}%")
        ax.set_xlabel("horizon"); ax.grid(alpha=.3)
    axes[0].legend(fontsize=6)
    save(fig, "fig_coverage", outdir)

    # scatter
    fig, axes = plt.subplots(1, 3, figsize=(9, 2.8), sharey=False)
    for ax, d in zip(axes, DS):
        P = preds[d]
        ax.scatter(P["truth"].ravel()[::37], P["pred"].ravel()[::37], s=2, alpha=.4)
        lo = min(P["truth"].min(), P["pred"].min()); hi = max(P["truth"].max(), P["pred"].max())
        ax.plot([lo, hi], [lo, hi], "r-", lw=1)
        ax.set_title(LBL[d]); ax.set_xlabel("observed"); ax.set_ylabel("predicted")
    save(fig, "fig_scatter", outdir)

    # forecast examples
    fig, axes = plt.subplots(3, 2, figsize=(8, 6), sharey=False)
    for r, d in enumerate(DS):
        P = preds[d]
        for c, node in enumerate((0, 5)):
            ax = axes[r, c]
            w = 10 + c * 40
            ax.plot(range(1, 13), P["truth"][w, :, node], "k-o", ms=3, label="observed")
            ax.plot(range(1, 13), P["pred"][w, :, node], "b-o", ms=3, label="pred")
            ax.set_title(f"{LBL[d]} sensor {node}"); ax.grid(alpha=.3)
    axes[0, 0].legend(fontsize=7)
    save(fig, "fig_forecast", outdir)

    # 15 panels: 5 windows x 3 datasets
    fig, axes = plt.subplots(3, 5, figsize=(11, 5.4), sharex=True)
    for r, d in enumerate(DS):
        P = preds[d]
        for c in range(5):
            ax = axes[r, c]
            w = c * 60
            ax.plot(range(1, 13), P["truth"][w, :, c], "k-", lw=1)
            ax.plot(range(1, 13), P["pred"][w, :, c], "b-", lw=1)
            if c == 0:
                ax.set_ylabel(LBL[d])
            ax.tick_params(labelsize=6)
    fig.suptitle("MCST-Net 12-step forecasts: 15 windows across 3 datasets (black: observed, blue: predicted)")
    save(fig, "fig_panels", outdir)
    print("figures written to", outdir)


if __name__ == "__main__":
    import sys
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if "--fig-dir" in sys.argv:
        args = [sys.argv[sys.argv.index("--fig-dir") + 1]]
    main(args[0] if args else "figs")
