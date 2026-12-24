"""Tests for experiments.phase41.portfolio."""

import numpy as np
import pandas as pd
import pytest

from experiments.phase41.portfolio import drawdown, realized, sharpe, targets

TICKERS = ["A", "B", "C", "D"]


def _market(n_days=40, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n_days, name="date")
    px = pd.DataFrame(100 * np.cumprod(1 + rng.normal(0, 0.01, (n_days, len(TICKERS))), axis=0),
                      index=dates, columns=TICKERS)
    return px.assign(**{"^IRX": 4.0})


def _scores(px, start=5, stop=25, seed=1):
    rng = np.random.default_rng(seed)
    idx = px.index[start:stop]
    return pd.DataFrame(rng.normal(size=(len(idx), len(TICKERS))), index=idx, columns=TICKERS)


def test_targets_are_dollar_neutral_with_unit_gross():
    w = targets(_scores(_market()))
    np.testing.assert_allclose(w.sum(axis=1), 0, atol=1e-12)
    np.testing.assert_allclose(w.abs().sum(axis=1), 1, atol=1e-12)


@pytest.mark.parametrize("complete", [False, True])
def test_costs_reduce_net_returns_in_proportion_to_turnover(complete):
    px = _market()
    daily = realized(targets(_scores(px)), px, 5, complete=complete)
    drag = daily.gross - daily.net
    np.testing.assert_allclose(drag, 0.0005 * daily.turnover, atol=1e-15)
    assert (daily.turnover >= 0).all() and daily.turnover.sum() > 0


@pytest.mark.parametrize("complete", [False, True])
def test_flat_forecasts_hold_nothing_and_earn_zero(complete):
    px = _market()
    scores = _scores(px)
    scores.loc[:] = 0.3  # identical forecast for every asset on every date
    daily = realized(targets(scores), px, 5, complete=complete)
    assert (daily[["gross", "net", "turnover", "gross_exposure"]] == 0).all().all()


def test_complete_accounting_opens_and_closes_the_book():
    px = _market()
    daily = realized(targets(_scores(px)), px, 5, complete=True)
    # opening trade is one 1/5 slice; last row closes the book
    assert daily.turnover.iloc[0] == pytest.approx(0.2)
    assert daily.gross_exposure.iloc[-1] > 0
    assert len(daily) == 20 - 1 + 5


def test_sharpe_and_drawdown_on_a_known_series():
    r = np.array([0.01, -0.01, 0.02, 0.0])
    expected = np.sqrt(252) * 0.005 / np.sqrt(5e-4 / 3)
    assert sharpe(r) == pytest.approx(expected)
    assert np.isnan(sharpe(np.zeros(10)))
    assert drawdown([0.10, -0.50, 0.20]) == pytest.approx(-0.5)
