"""Jackknife+ prediction intervals (Barber, Candes, Ramdas, Tibshirani 2021), evaluated leave-one-out.

For every project i: train on the others, then build an interval for i from the leave-one-out residuals of those
others. Each project therefore gets a genuinely out-of-sample point prediction and interval."""
from __future__ import annotations

import numpy as np

from . import models


def jackknife_plus(name: str, x, y, x0, levels=(0.8, 0.9)):
    """Interval at x0 for a model trained on (x, y). Returns (point, {level: (lo, hi)}) on the log scale."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    at_x0, at_xj = models.loo_pairs(name, x, y, x0)
    resid = np.abs(y - at_xj)
    n = len(x)
    out = {}
    for lvl in levels:
        alpha = 1 - lvl
        lo_k = int(np.floor(alpha * (n + 1)))
        hi_k = int(np.ceil((1 - alpha) * (n + 1)))
        lows = np.sort(at_x0 - resid)
        highs = np.sort(at_x0 + resid)
        lo = lows[lo_k - 1] if lo_k >= 1 else -np.inf
        hi = highs[hi_k - 1] if hi_k <= n else np.inf
        out[lvl] = (float(lo), float(hi))
    return float(models.predict(name, x, y, x0)), out


def loo_evaluate(name: str, size, effort, levels=(0.8, 0.9)):
    """Out-of-sample point prediction and jackknife+ interval for every project (all on the natural scale)."""
    x, y = np.log(np.asarray(size, float)), np.log(np.asarray(effort, float))
    n = len(x)
    pts = np.empty(n)
    lo = {l: np.empty(n) for l in levels}
    hi = {l: np.empty(n) for l in levels}
    for i in range(n):
        keep = np.arange(n) != i
        p, iv = jackknife_plus(name, x[keep], y[keep], x[i], levels)
        pts[i] = p
        for l in levels:
            lo[l][i], hi[l][i] = iv[l]
    return {"pred": np.exp(pts), "lo": {l: np.exp(v) for l, v in lo.items()}, "hi": {l: np.exp(v) for l, v in hi.items()}}
