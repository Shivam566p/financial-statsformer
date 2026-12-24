"""Unit tests for Phase 4 prior corruptions, cost monotonicity, and HAC/DM tests."""

import numpy as np
import pandas as pd
import pytest

from src.analysis import dm_hln_test, newey_west_mean_test
from src.sweeps import compute_cost_curve_for_series, corrupt_prior


def test_corrupt_prior_modes():
    raw = {"a": 0.1, "b": 0.2, "c": 0.2, "d": 0.9}

    real = corrupt_prior(raw, "real")
    assert real == raw

    uni = corrupt_prior(raw, "uniform")
    assert np.std(list(uni.values())) == 0.0

    s1 = corrupt_prior(raw, "shuffled", seed=7)
    s2 = corrupt_prior(raw, "shuffled", seed=7)
    assert s1 == s2
    assert sorted(s1.values()) == sorted(raw.values())

    inv = corrupt_prior(raw, "inverted")
    assert inv["a"] == pytest.approx(raw["d"])
    assert inv["d"] == pytest.approx(raw["a"])
    assert inv["b"] == pytest.approx(inv["c"])  # ties stay tied symmetrically


def test_cost_curve_zero_bps_and_monotonic():
    rng = np.random.default_rng(0)
    gross = pd.Series(rng.normal(0.0008, 0.006, size=300))
    to = pd.Series(np.full(300, 0.15))

    rows, _ = compute_cost_curve_for_series(gross, to, [0, 2, 5, 10, 25], {"run_id": "t"})
    assert np.isclose(rows[0]["net_sharpe"], rows[0]["gross_sharpe"], atol=1e-12)
    sharpes = [r["net_sharpe"] for r in rows]
    assert all(a > b for a, b in zip(sharpes[:-1], sharpes[1:]))


def test_newey_west_and_dm_hln_invariants():
    rng = np.random.default_rng(1)
    x = rng.normal(0.002, 0.01, size=500)
    nw = newey_west_mean_test(x, maxlags=5)
    assert nw["nw_se"] > 0
    assert 0.0 <= nw["p_val"] <= 1.0

    zeros = np.zeros(500)
    dm = dm_hln_test(zeros, horizon=5)
    assert dm["dm_hln"] == 0.0
    assert dm["p_val"] == 1.0