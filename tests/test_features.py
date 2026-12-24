"""Look-ahead tests for src.features."""

import numpy as np
import pandas as pd
import pytest

from src.features import build_features

UNIVERSE = ["SPY", "QQQ", "IWM", "TLT", "HYG", "GLD", "USO", "UUP", "XLF",
            "XLK", "XLE", "XLV", "SMH", "ITA", "XBI"]


def _prices(n_days=180, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2021-01-04", periods=n_days)
    paths = 100 * np.cumprod(1 + rng.normal(0.0003, 0.01, (n_days, len(UNIVERSE))), axis=0)
    return pd.DataFrame(paths, index=dates, columns=UNIVERSE)


def _by_date(frame):
    return frame.set_index(["date", "ticker"]).sort_index()


@pytest.mark.parametrize("high_dim", [False, True])
@pytest.mark.parametrize("cut", [100, 140])
def test_features_ignore_current_and_future_prices(high_dim, cut):
    prices = _prices()
    base = _by_date(build_features(prices, UNIVERSE, high_dim=high_dim))
    shocked = prices.copy()
    # change prices from `cut` onward; features up to `cut` must not change
    rng = np.random.default_rng(1)
    shocked.iloc[cut:] *= rng.uniform(0.5, 1.5, size=shocked.iloc[cut:].shape)
    moved = _by_date(build_features(shocked, UNIVERSE, high_dim=high_dim))
    t = prices.index[cut]
    before = base.loc[base.index.get_level_values("date") <= t]
    after = moved.loc[moved.index.get_level_values("date") <= t]
    assert len(before) > 0
    pd.testing.assert_frame_equal(before, after, check_exact=True)
    # sanity check: later features do change
    later = base.index.get_level_values("date") > t
    assert not np.allclose(base.loc[later].to_numpy(), moved.loc[later].to_numpy())


def test_feature_counts_match_task_definitions():
    prices = _prices()
    core = build_features(prices, UNIVERSE, high_dim=False)
    wide = build_features(prices, UNIVERSE, high_dim=True)
    assert core.shape[1] - 2 == 9
    assert wide.shape[1] - 2 == 51
    assert np.isfinite(wide.drop(columns=["date", "ticker"]).to_numpy()).all()
