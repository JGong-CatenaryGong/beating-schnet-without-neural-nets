"""Regression metrics and paired bootstrap statistics (eV units)."""
from __future__ import annotations

import numpy as np


def mae_ev(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y_true, dtype=np.float64) - np.asarray(y_pred, dtype=np.float64))))


def rmse_ev(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    d = np.asarray(y_true, dtype=np.float64) - np.asarray(y_pred, dtype=np.float64)
    return float(np.sqrt(np.mean(d * d)))


def paired_bootstrap_ci(
    y_true: np.ndarray,
    y_pred_a: np.ndarray,
    y_pred_b: np.ndarray,
    n_boot: int = 10_000,
    alpha: float = 0.05,
    seed: int = 20261228,
    chunk_size: int = 250,
) -> dict:
    """Paired bootstrap CI for mean MAE difference: mean(|y-pA| - |y-pB|).

    Negative mean difference means model A has lower MAE than model B.
    Indices are resampled jointly for both models (paired by molecule).
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    d = np.abs(y_true - np.asarray(y_pred_a, dtype=np.float64)) - np.abs(
        y_true - np.asarray(y_pred_b, dtype=np.float64)
    )
    n = len(d)
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=np.float64)
    done = 0
    while done < n_boot:
        k = min(chunk_size, n_boot - done)
        idx = rng.integers(0, n, size=(k, n), dtype=np.int64)
        means[done:done + k] = d[idx].mean(axis=1)
        done += k
    lo = float(np.quantile(means, alpha / 2.0))
    hi = float(np.quantile(means, 1.0 - alpha / 2.0))
    return {
        "mean_diff_ev": float(d.mean()),
        "ci_low_ev": lo,
        "ci_high_ev": hi,
        "n_boot": int(n_boot),
        "alpha": float(alpha),
        "seed": int(seed),
        "significant_negative": bool(hi < 0.0),
    }
