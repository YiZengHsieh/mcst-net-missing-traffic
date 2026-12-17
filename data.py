"""Data loading and missingness simulation for MCST-Net experiments.

Datasets (public, downloaded beforehand into the goal workspace):
  METR-LA  : speed (mph), 207 sensors, 34272 steps at 5 min (h5, pandas format
             read through h5py to avoid a pandas dependency).
  PEMS-BAY : speed (mph), 325 sensors, 52128 steps at 5 min (h5).
  PEMS08   : flow / occupancy / speed, 170 sensors, 17856 steps at 5 min (npz);
             channel 0 (flow, veh/5min) is used.

A fixed subset of 24 sensors (evenly spaced indices) and the first 3600 time
steps of each series are used so that every model trains on CPU in minutes.
Missingness is simulated deterministically (numpy Generator seeded per split):
  * random: each observed entry dropped i.i.d. with probability p;
  * block : contiguous blocks of length 6 steps are dropped for random sensors
            until the target rate p is reached.
Zeros already present in the raw speed series are treated as missing in the
mask for METR-LA / PEMS-BAY, following common practice for these benchmarks.
"""
import h5py
import numpy as np

DATA_ROOT = "/home/hatch/workspace/goals/ieee-t-its/hidden_files/data"
N_NODES = 24
N_STEPS = 3600
SEQ_IN = 12
SEQ_OUT = 12


def load_series(name):
    if name == "metrla":
        with h5py.File(f"{DATA_ROOT}/metr_la/metr_la.h5", "r") as f:
            arr = f["data/block0_values"][:].astype(np.float64)
        unit = "mph"
    elif name == "pemsbay":
        with h5py.File(f"{DATA_ROOT}/pems_bay/pems_bay.h5", "r") as f:
            arr = f["data/block0_values"][:].astype(np.float64)
        unit = "mph"
    elif name == "pems08":
        arr = np.load(f"{DATA_ROOT}/pems08/pems08.npz")["data"][:, :, 0].astype(np.float64)
        unit = "veh/5min"
    else:
        raise ValueError(name)
    idx = np.linspace(0, arr.shape[1] - 1, N_NODES).round().astype(int)
    arr = arr[:N_STEPS, idx]
    return arr, unit, idx


def observed_mask(name, arr):
    if name in ("metrla", "pemsbay"):
        return (arr > 0).astype(np.float64)
    return np.ones_like(arr)


def make_windows(arr, mask):
    n = arr.shape[0] - SEQ_IN - SEQ_OUT + 1
    X = np.stack([arr[i:i + SEQ_IN] for i in range(n)])
    M = np.stack([mask[i:i + SEQ_IN] for i in range(n)])
    Y = np.stack([arr[i + SEQ_IN:i + SEQ_IN + SEQ_OUT] for i in range(n)])
    return X, M, Y


def apply_missing(X, M, mode, rate, seed):
    """Return (X_masked, M_new). mode in {clean, random, block}."""
    if mode == "clean" or rate <= 0:
        return X.copy(), M.copy()
    rng = np.random.default_rng(seed)
    drop = np.zeros_like(M)
    if mode == "random":
        drop = (rng.random(M.shape) < rate).astype(np.float64)
    elif mode == "block":
        W, T, N = M.shape
        target = rate * M.size
        dropped = 0
        guard = 0
        while dropped < target and guard < 100000:
            guard += 1
            w = rng.integers(0, W)
            t0 = rng.integers(0, max(T - 5, 1))
            node = rng.integers(0, N)
            seg = drop[w, t0:t0 + 6, node]
            new = (seg == 0).sum()
            drop[w, t0:t0 + 6, node] = 1.0
            dropped += int(new)
    else:
        raise ValueError(mode)
    M2 = M * (1.0 - drop)
    return X * M2, M2


def build_adjacency(train_series, k=4):
    """Top-k correlation graph (row-normalized, self loops included)."""
    C = np.corrcoef(train_series.T)
    C = np.nan_to_num(C, nan=0.0)
    np.fill_diagonal(C, 0.0)
    A = np.zeros_like(C)
    for i in range(C.shape[0]):
        top = np.argsort(-np.abs(C[i]))[:k]
        A[i, top] = np.abs(C[i, top])
    A = A + np.eye(A.shape[0])
    A = A / A.sum(axis=1, keepdims=True)
    return A.astype(np.float32)


def split_indices(n):
    n_train = int(0.6 * n)
    n_cal = int(0.15 * n)
    n_val = int(0.10 * n)
    return (slice(0, n_train), slice(n_train, n_train + n_cal),
            slice(n_train + n_cal, n_train + n_cal + n_val),
            slice(n_train + n_cal + n_val, n))
