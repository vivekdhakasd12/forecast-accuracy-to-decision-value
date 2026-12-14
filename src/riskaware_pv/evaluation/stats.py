"""Is a difference between two policies real or luck?

Everything here works on *paired daily differences*: policy A's cost minus
policy B's cost on the same delivery day.  Pairing removes the huge day-to-day
swing that both policies share (a sunny day is good for everyone).

* :func:`dm_test`            Diebold-Mariano test with a Newey-West (HAC) variance,
                             so a few days of carry-over between neighbouring
                             days do not make the result look more certain.
* :func:`block_bootstrap_ci` confidence interval for the mean difference by
                             resampling whole blocks of consecutive days.
* :func:`holm`               Holm correction when several comparisons are made.
"""
from __future__ import annotations

import math

import numpy as np


def _hac_variance_of_mean(d: np.ndarray, lags: int) -> float:
    n = len(d)
    x = d - d.mean()
    var = float(x @ x) / n
    for k in range(1, lags + 1):
        w = 1.0 - k / (lags + 1.0)                 # Bartlett weights
        var += 2.0 * w * float(x[k:] @ x[:-k]) / n
    return max(var, 1e-18) / n


def dm_test(diff: np.ndarray, lags: int | None = None) -> dict:
    """Two-sided test that the mean of ``diff`` is zero."""
    d = np.asarray(diff, dtype=float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 10:
        raise ValueError("need at least 10 paired days")
    if lags is None:
        lags = int(np.floor(4 * (n / 100.0) ** (2.0 / 9.0)))   # Newey-West rule
    se = math.sqrt(_hac_variance_of_mean(d, lags))
    stat = float(d.mean() / se)
    p = math.erfc(abs(stat) / math.sqrt(2.0))                  # normal, two-sided
    return {"mean": float(d.mean()), "se": se, "stat": stat, "p": float(p),
            "n": n, "lags": lags}


def block_bootstrap_ci(diff: np.ndarray, block: int = 7, n_boot: int = 4000,
                       level: float = 0.95, seed: int = 0) -> tuple[float, float]:
    """Moving-block bootstrap interval for the mean of ``diff``."""
    d = np.asarray(diff, dtype=float)
    d = d[np.isfinite(d)]
    n = len(d)
    block = max(1, min(block, n))
    n_blocks = int(np.ceil(n / block))
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n - block + 1, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n_boot, -1)[:, :n]
    means = d[idx].mean(axis=1)
    lo, hi = np.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(lo), float(hi)


def holm(pvalues: list[float]) -> list[float]:
    """Holm-adjusted p-values, in the original order."""
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


def compare(a: np.ndarray, b: np.ndarray, block: int = 7, seed: int = 0) -> dict:
    """Paired comparison of two daily cost series (negative mean: ``a`` is cheaper)."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    out = dm_test(d)
    out["ci_lo"], out["ci_hi"] = block_bootstrap_ci(d, block=block, seed=seed)
    return out
