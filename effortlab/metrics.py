"""Accuracy and calibration metrics, all computed on leave-one-out predictions."""
from __future__ import annotations

import numpy as np
from scipy import stats as sps


def wilson(k: int, n: int, z: float = 1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return float(max(0.0, c - h)), float(min(1.0, c + h))


def point_metrics(pred, actual) -> dict:
    pred, actual = np.asarray(pred, float), np.asarray(actual, float)
    log_err = np.log(pred / actual)
    mre = np.abs(pred - actual) / actual
    n = len(actual)
    out = {"n": n,
           "median_abs_log_error": float(np.median(np.abs(log_err))),
           "median_mre": float(np.median(mre)),
           "pred10": float(np.mean(mre <= 0.10)), "pred25": float(np.mean(mre <= 0.25)), "pred50": float(np.mean(mre <= 0.50)),
           "bias_median_log_ratio": float(np.median(log_err))}
    for lvl in (0.8, 0.9):
        out[f"factor_{int(lvl * 100)}"] = float(np.exp(np.quantile(np.abs(log_err), lvl)))
    out["pred10_wilson95"] = wilson(int(round(out["pred10"] * n)), n)
    out["pred25_wilson95"] = wilson(int(round(out["pred25"] * n)), n)
    return out


def interval_metrics(actual, lo, hi) -> dict:
    actual, lo, hi = (np.asarray(a, float) for a in (actual, lo, hi))
    n = len(actual)
    k = int(np.sum((actual >= lo) & (actual <= hi)))
    finite = np.isfinite(lo) & np.isfinite(hi)
    ratio = hi[finite] / lo[finite]
    return {"coverage": k / n, "coverage_wilson95": wilson(k, n), "median_width_ratio": float(np.median(ratio)) if finite.any() else None,
            "unbounded_share": float(1 - finite.mean())}


def paired_wilcoxon(err_a, err_b) -> dict:
    """Is |log error| of A lower than B's, paired by project? Two-sided Wilcoxon signed-rank."""
    a, b = np.abs(np.asarray(err_a, float)), np.abs(np.asarray(err_b, float))
    d = a - b
    if np.allclose(d, 0):
        return {"median_diff": 0.0, "p_value": 1.0}
    return {"median_diff": float(np.median(d)), "p_value": float(sps.wilcoxon(a, b, zero_method="wilcox").pvalue)}
