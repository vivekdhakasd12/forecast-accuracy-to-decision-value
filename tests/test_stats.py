"""The paired-difference statistics behave as statistics should."""
from __future__ import annotations

import numpy as np

from riskaware_pv.evaluation import stats as ST


def test_no_real_difference_is_rarely_called_significant():
    rng = np.random.default_rng(0)
    hits = sum(ST.dm_test(rng.normal(0, 30, 400))["p"] < 0.05 for _ in range(400))
    assert 5 <= hits <= 40                      # about 5% false alarms


def test_a_real_difference_is_found():
    rng = np.random.default_rng(1)
    out = ST.compare(rng.normal(-6, 30, 1000), np.zeros(1000))
    assert out["p"] < 0.001 and out["ci_hi"] < 0 and out["mean"] < 0


def test_carry_over_between_days_widens_the_uncertainty():
    rng = np.random.default_rng(2)
    e = rng.normal(0, 1, 2000)
    sticky = np.convolve(e, np.ones(5) / 5, mode="same") * 5 ** 0.5
    assert ST.dm_test(sticky)["se"] > 1.5 * ST.dm_test(sticky, lags=0)["se"]


def test_interval_contains_the_true_mean_most_of_the_time():
    rng = np.random.default_rng(3)
    inside = 0
    for i in range(200):
        lo, hi = ST.block_bootstrap_ci(rng.normal(2.0, 10, 300), n_boot=500, seed=i)
        inside += lo <= 2.0 <= hi
    assert inside >= 175                        # close to 95%


def test_holm_is_never_more_optimistic_than_the_raw_p():
    p = [0.01, 0.04, 0.03, 0.20]
    adj = ST.holm(p)
    assert all(a >= r for a, r in zip(adj, p))
    assert adj[0] == 0.04 and max(adj) <= 1.0
