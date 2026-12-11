"""Size-only estimators, all on the log scale (x = ln size, y = ln effort).

Each model exposes `loo_pairs`: for a test point x0 and a training set (x, y), the prediction at x0 and at every
training point x_j of the model fitted WITHOUT point j. That is exactly what jackknife+ needs, computed in closed
form instead of n refits. `predict` fits on all of (x, y) and predicts at x0. `brute_loo_pairs` is the slow
reference used by the tests."""
from __future__ import annotations

import numpy as np

MODELS = ["median_productivity", "loglog_ols", "analogy_k1", "analogy_k2", "analogy_k3", "analogy_k5"]


def _k(name: str) -> int:
    return int(name.split("_k")[1])


def predict(name: str, x, y, x0):
    x, y, x0 = (np.asarray(a, float) for a in (x, y, x0))
    if name == "median_productivity":
        return x0 + np.median(y - x)
    if name == "loglog_ols":
        Z = np.column_stack([np.ones_like(x), x])
        beta = np.linalg.lstsq(Z, y, rcond=None)[0]
        return beta[0] + beta[1] * x0
    if name.startswith("analogy_k"):
        k = min(_k(name), len(x))
        x0a = np.atleast_1d(x0)
        out = np.empty(len(x0a))
        for i, v in enumerate(x0a):
            order = np.argsort(np.abs(x - v), kind="stable")[:k]
            out[i] = y[order].mean()
        return out if np.ndim(x0) else out[0]
    raise ValueError(name)


def brute_loo_pairs(name, x, y, x0):
    """Reference implementation: refit n times."""
    n = len(x)
    at_x0, at_xj = np.empty(n), np.empty(n)
    for j in range(n):
        keep = np.arange(n) != j
        at_x0[j] = predict(name, x[keep], y[keep], x0)
        at_xj[j] = predict(name, x[keep], y[keep], x[j])
    return at_x0, at_xj


def loo_pairs(name, x, y, x0):
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(x)
    if name == "median_productivity":
        d = y - x
        s = np.sort(d)
        rank = np.empty(n, int)
        rank[np.argsort(d, kind="stable")] = np.arange(n)
        m = n - 1
        if m % 2 == 1:
            p = (m - 1) // 2
            med = np.where(p < rank, s[p], s[np.minimum(p + 1, n - 1)])
        else:
            p1, p2 = m // 2 - 1, m // 2
            a = np.where(p1 < rank, s[p1], s[np.minimum(p1 + 1, n - 1)])
            b = np.where(p2 < rank, s[p2], s[np.minimum(p2 + 1, n - 1)])
            med = (a + b) / 2
        return x0 + med, x + med
    if name == "loglog_ols":
        Z = np.column_stack([np.ones(n), x])
        A_inv = np.linalg.inv(Z.T @ Z)
        beta = A_inv @ Z.T @ y
        e = y - Z @ beta
        h = np.einsum("ij,jk,ik->i", Z, A_inv, Z)
        corr = (e / (1 - h))[:, None] * (Z @ A_inv)  # row j: (A^-1 z_j)^T e_j/(1-h_j)
        beta_j = beta[None, :] - corr
        z0 = np.array([1.0, x0])
        return beta_j @ z0, y - e / (1 - h)
    if name.startswith("analogy_k"):
        k = _k(name)
        if k >= n:
            raise ValueError("k must be smaller than the training size")
        at_x0 = np.empty(n)
        top0 = np.argsort(np.abs(x - x0), kind="stable")[: k + 1]
        base0 = y[top0[:k]].sum()
        for j in range(n):
            at_x0[j] = (base0 - y[j] + y[top0[k]]) / k if j in top0[:k] else base0 / k
        at_xj = np.empty(n)
        for j in range(n):
            order = np.argsort(np.abs(x - x[j]), kind="stable")
            order = order[order != j][:k]
            at_xj[j] = y[order].mean()
        return at_x0, at_xj
    raise ValueError(name)
