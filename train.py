"""Train MCST-Net, its ablations and the baselines on three public datasets
and evaluate under clean / random-missing / block-missing test inputs, with
split-conformal calibration of the full model on the calibration split.

Protocol (identical for every dataset):
  subset 24 sensors x first 3600 steps; windows 12 -> 12;
  split 60% train / 15% calibration / 10% validation / 15% test (chronological);
  z-score normalization from the observed training entries only;
  neural models: Adam lr 1e-3, batch 32, epochs 20, seed 42, CPU 1 thread;
  training-time missingness augmentation (full model and graph/mask ablations):
  each batch is corrupted with random missing rate ~ U{0, .1, .2, .3};
  conformal: per-horizon (1-alpha) quantile of |residual| on calibration
  windows (alpha=0.1), intervals evaluated on test (PICP / MPIW).

Outputs: results/results.json, results/results.csv,
         results/pred_<dataset>.npz, results/history_<dataset>.json
"""
import json
import os
import time

import numpy as np
import torch

torch.set_num_threads(1)

from data import (apply_missing, build_adjacency, load_series, make_windows,
                  observed_mask, split_indices)
from model import GRUZero, MCSTNet, TCNLite, count_params

SEED = 42
EPOCHS = 20
BATCH = 32
LR = 1e-3
HIDDEN = 32
ALPHA = 0.1
RESULTS = os.path.join(os.path.dirname(__file__), "results")


def delta_channel(mask):
    """Time since last observation (in steps, capped at SEQ_IN), per window."""
    B, T, N = mask.shape
    d = np.zeros_like(mask)
    last = np.full((B, N), -1.0)
    for t in range(T):
        obs = mask[:, t, :] > 0
        last = np.where(obs, t, last)
        d[:, t, :] = np.where(last < 0, T, t - last)
    return (d / T).astype(np.float32)


def make_tensors(X, M, Y, mean, std):
    Xn = ((X - mean) / std) * M
    return (torch.tensor(Xn, dtype=torch.float32),
            torch.tensor(M, dtype=torch.float32),
            torch.tensor(delta_channel(M), dtype=torch.float32),
            torch.tensor((Y - mean) / std, dtype=torch.float32))


def train_neural(model, tensors, epochs=EPOCHS, augment=True, seed=SEED):
    torch.manual_seed(seed)
    X, M, D, Y = tensors
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    n = X.shape[0]
    hist = []
    rng = np.random.default_rng(seed)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        tot, cnt = 0.0, 0
        for i in range(0, n, BATCH):
            idx = perm[i:i + BATCH]
            xb, mb, db, yb = X[idx], M[idx], D[idx], Y[idx]
            if augment:
                rate = float(rng.choice([0.0, 0.1, 0.2, 0.3]))
                if rate > 0:
                    xm, mm = apply_missing(xb.numpy() * 0 + (xb.numpy()),
                                           mb.numpy(), "random", rate,
                                           seed=int(rng.integers(1 << 30)))
                    # xb is already in normalized space with zeros at missing;
                    # re-apply: masked entries stay zero because mask applied.
                    xb = torch.tensor(xm * mm, dtype=torch.float32)
                    mb = torch.tensor(mm, dtype=torch.float32)
                    db = torch.tensor(delta_channel(mm), dtype=torch.float32)
            opt.zero_grad()
            pred = model(xb, mb, db)
            loss = torch.mean(torch.abs(pred - yb))
            loss.backward()
            opt.step()
            tot += float(loss) * len(idx)
            cnt += len(idx)
        hist.append(tot / cnt)
    return hist


@torch.no_grad()
def predict(model, tensors):
    model.eval()
    X, M, D, Y = tensors
    preds = []
    for i in range(0, X.shape[0], 128):
        preds.append(model(X[i:i + 128], M[i:i + 128], D[i:i + 128]).numpy())
    return np.concatenate(preds)


def metrics(pred_n, y_n, mean, std):
    pred = pred_n * std + mean
    y = y_n * std + mean
    err = pred - y
    mae = float(np.abs(err).mean())
    rmse = float(np.sqrt((err ** 2).mean()))
    denom = np.maximum(np.abs(y), 1e-6)
    mape = float((np.abs(err) / denom).mean() * 100)
    per_h = np.abs(err).mean(axis=(0, 2))
    return {"MAE": mae, "RMSE": rmse, "MAPE_pct": mape,
            "MAE_per_horizon": per_h.tolist()}, pred, y


def conformal_quantiles(cal_pred_n, cal_y_n):
    res = np.abs(cal_pred_n - cal_y_n)  # (W, H, N)
    W = res.shape[0]
    qs = []
    for h in range(res.shape[1]):
        s = np.sort(res[:, h, :].ravel())
        k = int(np.ceil((W * res.shape[2] + 1) * (1 - ALPHA))) - 1
        k = min(max(k, 0), s.size - 1)
        qs.append(float(s[k]))
    return np.array(qs)


def run_dataset(name):
    t0 = time.time()
    arr, unit, node_idx = load_series(name)
    mask = observed_mask(name, arr)
    X, M, Y = make_windows(arr, mask)
    s_tr, s_cal, s_val, s_te = split_indices(X.shape[0])
    train_series = arr[: int(0.6 * arr.shape[0])]
    obs = mask[: int(0.6 * arr.shape[0])] > 0
    mean = float(arr[: int(0.6 * arr.shape[0])][obs].mean())
    std = float(arr[: int(0.6 * arr.shape[0])][obs].std())
    adj = build_adjacency(np.where(obs, train_series, np.nanmean(train_series)))
    # fill NaN rows for corr: replace missing with column mean before corr
    filled = train_series.copy()
    col_mean = np.where(obs, train_series, 0).sum(0) / np.maximum(obs.sum(0), 1)
    filled = np.where(obs, filled, col_mean)
    adj = build_adjacency(filled)

    def tensors_for(sl, mode, rate, seed):
        Xm, Mm = apply_missing(X[sl], M[sl], mode, rate, seed)
        return make_tensors(Xm, Mm, Y[sl], mean, std)

    clean_tr = tensors_for(s_tr, "clean", 0, SEED)
    clean_cal = tensors_for(s_cal, "clean", 0, SEED)
    clean_te = tensors_for(s_te, "clean", 0, SEED)
    rand_te = tensors_for(s_te, "random", 0.2, SEED + 1)
    block_te = tensors_for(s_te, "block", 0.2, SEED + 2)
    rand_cal = tensors_for(s_cal, "random", 0.2, SEED + 3)

    models = {}
    histories = {}

    def add_neural(key, model, augment):
        ts = time.time()
        hist = train_neural(model, clean_tr, augment=augment)
        histories[key] = hist
        entry = {"params": count_params(model), "train_seconds": time.time() - ts}
        for cond, tt in [("clean", clean_te), ("random20", rand_te),
                         ("block20", block_te)]:
            m, _, _ = metrics(predict(model, tt), tt[3].numpy(), mean, std)
            entry[cond] = m
        models[key] = (model, entry)

    add_neural("MCSTNet", MCSTNet(24, adj, HIDDEN), augment=True)
    add_neural("w/o graph", MCSTNet(24, adj, HIDDEN, use_graph=False), augment=True)
    add_neural("w/o mask", MCSTNet(24, adj, HIDDEN, use_mask=False), augment=False)
    add_neural("GRU-zero", GRUZero(24, HIDDEN), augment=False)
    add_neural("TCN-lite", TCNLite(24, HIDDEN), augment=False)

    # Non-neural baselines
    def add_simple(key, fn):
        entry = {"params": 0, "train_seconds": 0.0}
        for cond, tt in [("clean", clean_te), ("random20", rand_te),
                         ("block20", block_te)]:
            pred_n = fn(tt)
            m, _, _ = metrics(pred_n, tt[3].numpy(), mean, std)
            entry[cond] = m
        models[key] = (None, entry)

    def persistence(tt):
        X, M, D, Y = tt
        last = X[:, -1, :].unsqueeze(1).repeat(1, 12, 1)
        return last.numpy()

    def hist_avg(tt):
        X, M, D, Y = tt
        return X.mean(dim=1, keepdim=True).repeat(1, 12, 1).numpy()

    add_simple("Persistence", persistence)
    add_simple("HistoricalAvg", hist_avg)

    # Ridge on flattened masked inputs (clean training inputs)
    from sklearn.linear_model import Ridge
    Xtr = (clean_tr[0] * clean_tr[1]).numpy().reshape(len(clean_tr[0]), -1)
    Ytr = clean_tr[3].numpy().transpose(0, 2, 1).reshape(len(clean_tr[0]), -1)
    ridge = Ridge(alpha=10.0)
    ts = time.time()
    ridge.fit(Xtr, Ytr)
    ridge_entry = {"params": int(Xtr.shape[1] * Ytr.shape[1]),
                   "train_seconds": time.time() - ts}
    for cond, tt in [("clean", clean_te), ("random20", rand_te),
                     ("block20", block_te)]:
        Xt = (tt[0] * tt[1]).numpy().reshape(len(tt[0]), -1)
        pred_n = ridge.predict(Xt).reshape(len(tt[0]), 24, 12).transpose(0, 2, 1)
        m, _, _ = metrics(pred_n, tt[3].numpy(), mean, std)
        ridge_entry[cond] = m
    models["Ridge"] = (None, ridge_entry)

    # Conformal calibration for the full model
    full_model = models["MCSTNet"][0]
    cal_pred_clean = predict(full_model, clean_cal)
    q_clean = conformal_quantiles(cal_pred_clean, clean_cal[3].numpy())
    cal_pred_rand = predict(full_model, rand_cal)
    q_rand = conformal_quantiles(cal_pred_rand, rand_cal[3].numpy())
    conf = {}
    for cond, tt, q in [("clean", clean_te, q_clean), ("random20", rand_te, q_rand)]:
        pred_n = predict(full_model, tt)
        pred = pred_n * std + mean
        y = tt[3].numpy() * std + mean
        lo = pred - q[None, :, None] * std
        hi = pred + q[None, :, None] * std
        picp = float(((y >= lo) & (y <= hi)).mean())
        mpiw = float((hi - lo).mean())
        conf[cond] = {"PICP90": picp, "MPIW": mpiw,
                      "q_per_horizon": (q * std).tolist()}

    # Missing-rate sensitivity of the full model (random missing)
    sens = {}
    for rate in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5):
        tt = tensors_for(s_te, "random", rate, SEED + 10)
        m, _, _ = metrics(predict(full_model, tt), tt[3].numpy(), mean, std)
        sens[str(rate)] = m

    # Save test predictions of the full model (clean) for figures
    pred_n = predict(full_model, clean_te)
    _, pred_u, y_u = metrics(pred_n, clean_te[3].numpy(), mean, std)
    np.savez(os.path.join(RESULTS, f"pred_{name}.npz"),
             pred=pred_u, truth=y_u)
    with open(os.path.join(RESULTS, f"history_{name}.json"), "w") as f:
        json.dump(histories, f)

    out = {
        "unit": unit, "node_idx": node_idx.tolist(),
        "n_windows": int(X.shape[0]),
        "n_train": int(s_tr.stop - s_tr.start), "n_cal": int(s_cal.stop - s_cal.start),
        "n_val": int(s_val.stop - s_val.start), "n_test": int(s_te.stop - s_te.start),
        "mean": mean, "std": std,
        "raw_missing_pct": float((1 - mask[:3600]).mean() * 100),
        "models": {k: v[1] for k, v in models.items()},
        "conformal": conf, "sensitivity": sens,
        "seconds": time.time() - t0,
    }
    print(f"[{name}] done in {out['seconds']:.0f}s "
          f"full clean MAE={models['MCSTNet'][1]['clean']['MAE']:.3f} "
          f"random20 MAE={models['MCSTNet'][1]['random20']['MAE']:.3f}", flush=True)
    return out


def main():
    os.makedirs(RESULTS, exist_ok=True)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    all_out = {"seed": SEED, "epochs": EPOCHS, "hidden": HIDDEN,
               "alpha": ALPHA, "datasets": {}}
    t0 = time.time()
    for name in ("metrla", "pemsbay", "pems08"):
        all_out["datasets"][name] = run_dataset(name)
    all_out["total_seconds"] = time.time() - t0
    with open(os.path.join(RESULTS, "results.json"), "w") as f:
        json.dump(all_out, f, indent=1)
    rows = []
    for ds, d in all_out["datasets"].items():
        for model, e in d["models"].items():
            for cond in ("clean", "random20", "block20"):
                if cond in e:
                    rows.append(f"{ds},{model},{cond},{e[cond]['MAE']:.4f},"
                                f"{e[cond]['RMSE']:.4f},{e[cond]['MAPE_pct']:.3f}")
    with open(os.path.join(RESULTS, "results.csv"), "w") as f:
        f.write("dataset,model,condition,MAE,RMSE,MAPE_pct\n" + "\n".join(rows))
    print(f"ALL DONE {all_out['total_seconds']:.0f}s")


if __name__ == "__main__":
    main()
