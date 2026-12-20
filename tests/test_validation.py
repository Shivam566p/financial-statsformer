import numpy as np
import pandas as pd
import pytest

from src.backtest import evaluate_predictions
from src.data_loader import build_targets
from src.features import build_features
from src.validation import PurgedWalkForwardSplit

TEST_UNIVERSE = ["SPY", "TLT", "USO", "UUP", "GLD", "HYG", "XLE", "XLK", "IWM"]


def _make_synthetic_prices(n_days: int = 240, seed: int = 42) -> pd.DataFrame:
    """Create reproducible positive price histories plus a ^IRX yield column."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-02", periods=n_days)
    data = {}
    for ticker in TEST_UNIVERSE:
        rets = rng.normal(0.0003, 0.012, size=n_days)
        data[ticker] = 100.0 * np.cumprod(1.0 + rets)
    data["^IRX"] = np.full(n_days, 4.0)  # 4% annualized T-bill yield
    return pd.DataFrame(data, index=dates)


def _make_synthetic_panel(n_days: int = 260, n_tickers: int = 3) -> pd.DataFrame:
    dates = pd.bdate_range("2020-01-02", periods=n_days)
    tickers = TEST_UNIVERSE[:n_tickers]
    idx = pd.MultiIndex.from_product([dates, tickers], names=["date", "ticker"])
    return idx.to_frame(index=False)


def test_purge_embargo_gap_and_no_overlap():
    panel = _make_synthetic_panel(n_days=260, n_tickers=3)
    dates = panel["date"]
    unique_dates = np.sort(pd.to_datetime(dates).unique())

    train_w, test_w, purge_d, embargo_d = 100, 21, 5, 5
    splitter = PurgedWalkForwardSplit(
        train_window_days=train_w,
        test_window_days=test_w,
        purge_days=purge_d,
        embargo_days=embargo_d,
    )

    folds = list(splitter.split(dates))
    assert len(folds) > 0

    for train_idx, test_idx in folds:
        assert len(np.intersect1d(train_idx, test_idx)) == 0

        train_dates = np.sort(pd.to_datetime(dates.iloc[train_idx]).unique())
        test_dates = np.sort(pd.to_datetime(dates.iloc[test_idx]).unique())

        assert len(train_dates) == train_w
        assert train_dates[-1] < test_dates[0]

        train_end_pos = int(np.searchsorted(unique_dates, train_dates[-1]))
        test_start_pos = int(np.searchsorted(unique_dates, test_dates[0]))
        gap_between = test_start_pos - train_end_pos - 1
        assert gap_between == purge_d + embargo_d


@pytest.mark.parametrize("test_window_days", [5, 21, 63])
def test_contiguous_oos_across_refit_cadences(test_window_days: int):
    panel = _make_synthetic_panel(n_days=260, n_tickers=3)
    dates = panel["date"]
    unique_dates = np.sort(pd.to_datetime(dates).unique())

    train_w, purge_d, embargo_d = 100, 5, 5
    splitter = PurgedWalkForwardSplit(
        train_window_days=train_w,
        test_window_days=test_window_days,
        purge_days=purge_d,
        embargo_days=embargo_d,
    )

    all_test_idx = []
    prev_end_pos = None
    for _, test_idx in splitter.split(dates):
        all_test_idx.append(test_idx)
        test_dates = np.sort(pd.to_datetime(dates.iloc[test_idx]).unique())
        curr_start_pos = int(np.searchsorted(unique_dates, test_dates[0]))
        curr_end_pos = int(np.searchsorted(unique_dates, test_dates[-1]))

        if prev_end_pos is not None:
            assert curr_start_pos == prev_end_pos + 1
        prev_end_pos = curr_end_pos

    flat_test = np.concatenate(all_test_idx)
    assert len(flat_test) == len(np.unique(flat_test))

    covered_dates = np.sort(pd.to_datetime(dates.iloc[flat_test]).unique())
    expected_dates = unique_dates[train_w + purge_d + embargo_d :]
    assert np.array_equal(covered_dates, expected_dates)


@pytest.mark.parametrize("high_dim, expected_cols", [(False, 11), (True, 53)])
def test_features_strictly_lagged_no_future_leakage(high_dim: bool, expected_cols: int):
    prices = _make_synthetic_prices(n_days=220)
    base_feats = build_features(prices, TEST_UNIVERSE, high_dim=high_dim)

    assert base_feats.shape[1] == expected_cols
    assert base_feats.isna().sum().sum() == 0
    num_vals = base_feats.select_dtypes(include=[np.number])
    assert np.isinf(num_vals).sum().sum() == 0

    shock_idx = 160
    shock_date = prices.index[shock_idx]
    next_date = prices.index[shock_idx + 1]

    perturbed = prices.copy()
    perturbed.iloc[shock_idx] = perturbed.iloc[shock_idx] * 5.0
    pert_feats = build_features(perturbed, TEST_UNIVERSE, high_dim=high_dim)

    base_before = base_feats[base_feats["date"] <= shock_date].reset_index(drop=True)
    pert_before = pert_feats[pert_feats["date"] <= shock_date].reset_index(drop=True)
    pd.testing.assert_frame_equal(base_before, pert_before)

    # Confirm the shock actually propagates starting on the next trading day
    base_next = base_feats[base_feats["date"] == next_date].reset_index(drop=True)
    pert_next = pert_feats[pert_feats["date"] == next_date].reset_index(drop=True)
    assert not base_next["ret_1d"].equals(pert_next["ret_1d"])


def test_build_targets_alignment():
    prices = _make_synthetic_prices(n_days=50)
    cfg = {"universe": TEST_UNIVERSE, "risk_free_ticker": "^IRX", "horizon_days": 5}
    targets = build_targets(prices, cfg)

    assert targets["date"].max() == prices.index[-6]
    assert targets["target_excess_ret"].isna().sum() == 0

    d = prices.index[10]
    expected = (
        prices.loc[prices.index[15], "SPY"] / prices.loc[d, "SPY"] - 1.0
    ) - (prices.loc[d, "^IRX"] / 100.0 / 252.0) * 5
    actual = targets.loc[
        (targets["date"] == d) & (targets["ticker"] == "SPY"),
        "target_excess_ret",
    ].iloc[0]
    assert np.isclose(actual, expected)


def test_vol_overlay_strictly_lagged_no_future_leakage():
    prices = _make_synthetic_prices(n_days=150)
    cfg = {
        "universe": TEST_UNIVERSE,
        "risk_free_ticker": "^IRX",
        "horizon_days": 5,
        "tx_cost_bps": [2, 5],
        "vol_overlay": {
            "lookback_days": 10,
            "target_vol_annual": 0.10,
            "max_leverage": 2.0,
        },
    }

    rng = np.random.default_rng(7)
    rows = []
    for d in prices.index[20:]:
        for t in TEST_UNIVERSE:
            rows.append(
                {
                    "date": d,
                    "ticker": t,
                    "y_true": rng.normal(0.0, 0.02),
                    "y_pred": rng.normal(0.0, 0.01),
                }
            )
    preds = pd.DataFrame(rows)

    _, base_daily = evaluate_predictions(preds, prices, cfg, use_vol_overlay=True)

    shock_date = prices.index[100]
    perturbed = prices.copy()
    perturbed.loc[shock_date, TEST_UNIVERSE] = (
        perturbed.loc[shock_date, TEST_UNIVERSE] * 3.0
    )
    _, pert_daily = evaluate_predictions(preds, perturbed, cfg, use_vol_overlay=True)

    # Prior returns and same-day opening turnover cannot see shock_date's close
    pd.testing.assert_series_equal(
        base_daily.loc[base_daily.index < shock_date, "gross_ret"],
        pert_daily.loc[pert_daily.index < shock_date, "gross_ret"],
    )
    pd.testing.assert_series_equal(
        base_daily.loc[base_daily.index <= shock_date, "turnover"],
        pert_daily.loc[pert_daily.index <= shock_date, "turnover"],
    )