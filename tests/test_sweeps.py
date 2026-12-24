"""Smoke test for a small sweep in src.sweeps."""

import numpy as np
import pandas as pd

from src.analysis import analyze_weights
from src.sweeps import _save_run_artifacts, compute_daily_ic, run_statsformer_prior_wf

FEATURES = [f"f{i}" for i in range(4)]
CFG = {"statsformer": {"temperatures": [0.0, 1.0], "epsilon": 0.05, "inner_folds": 3,
                       "meta_mode": "nonneg_simplex"}}


def _panel(n_dates=130, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-02", periods=n_dates)
    rows = pd.MultiIndex.from_product([dates, ["A", "B", "C"]], names=["date", "ticker"]).to_frame(index=False)
    x = rng.normal(size=(len(rows), len(FEATURES)))
    rows[FEATURES] = x
    rows["y_true"] = 0.01 * x[:, 0] + rng.normal(0, 0.01, len(rows))
    return rows


def test_minimal_sweep_writes_non_empty_artifacts(tmp_path):
    panel = _panel()
    prior = dict(zip(FEATURES, [0.9, 0.5, 0.2, 0.1]))
    preds, weights = run_statsformer_prior_wf(panel, FEATURES, prior, CFG, "toy", "real", None,
                                              train_window_days=60, test_window_days=20,
                                              purge_days=5, embargo_days=5)
    assert len(preds) > 0 and np.isfinite(preds.y_pred).all()
    # weights used to be dropped from the fold records
    weight_df = pd.DataFrame(weights)
    weight_cols = [c for c in weight_df.columns if "__t" in c]
    assert len(weight_cols) == 4
    np.testing.assert_allclose(weight_df[weight_cols].sum(axis=1), 1)

    ic = compute_daily_ic(preds)
    days = ic.date.sort_values().reset_index(drop=True)
    rng = np.random.default_rng(2)
    daily = pd.DataFrame({"date": days, "gross_ret": rng.normal(0, 0.01, len(days)),
                          "turnover": np.full(len(days), 0.2)})
    summary = _save_run_artifacts(preds, daily, ic, weight_df, "toy_run", tmp_path)
    assert summary["n_days"] == len(days)

    expected = {"toy_run_preds.csv": {"date", "ticker", "y_true", "y_pred", "fold"},
                "toy_run_daily.csv": {"date", "gross_ret_std", "turnover_std", "daily_rank_ic"},
                "toy_run_weights.csv": {"fold", "test_start", *weight_cols}}
    for name, columns in expected.items():
        path = tmp_path / name
        assert path.stat().st_size > 10, name
        frame = pd.read_csv(path)
        assert len(frame) > 0 and columns <= set(frame.columns), name

    diagnostics = analyze_weights(tmp_path / "toy_run_weights.csv", {"shock": ["2023-03-01", "2023-04-01"]})
    assert len(diagnostics) > 0
