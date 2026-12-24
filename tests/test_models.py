"""Tests for src.statsformer_ts and src.models."""

import numpy as np
import pandas as pd
import pytest

from src.models import make_model
from src.priors import FeaturePriorTS, apply_prior_mode
from src.statsformer_ts import StatsformerTS

N_DATES, N_TICKERS, N_FEATURES = 160, 3, 9
PRIOR = np.array([0.42, 0.52, 0.48, 0.62, 0.38, 0.43, 0.31, 0.54, 0.57])


def _panel(seed=0):
    rng = np.random.default_rng(seed)
    dates = np.repeat(pd.bdate_range("2022-01-03", periods=N_DATES).to_numpy(), N_TICKERS)
    x = rng.normal(size=(len(dates), N_FEATURES))
    y = 0.01 * x[:, 3] - 0.005 * x[:, 0] + rng.normal(0, 0.01, len(dates))
    return x, y, dates


def _fit(prior, seed=0):
    x, y, dates = _panel(seed)
    train = dates < np.unique(dates)[120]
    model = StatsformerTS(prior_scores=prior, inner_folds=3, random_state=42)
    model.fit(x[train], y[train], dates=dates[train])
    return model, model.predict(x[~train]), int((~train).sum())


def test_statsformer_shapes_and_simplex_weights():
    model, pred, n_test = _fit(PRIOR)
    assert pred.shape == (n_test,)
    assert np.isfinite(pred).all()
    weights = np.array(list(model.meta_weights_.values()))
    assert len(weights) == 8  # 2 learners x 4 temperatures
    assert all("__t" in name for name in model.meta_weights_)
    assert (weights >= 0).all() and weights.sum() == pytest.approx(1)


def test_statsformer_is_deterministic():
    _, first, _ = _fit(PRIOR)
    _, second, _ = _fit(PRIOR)
    np.testing.assert_array_equal(first, second)


def test_statsformer_rejects_mismatched_prior():
    x, y, dates = _panel()
    with pytest.raises(ValueError, match="Feature count mismatch"):
        StatsformerTS(prior_scores=PRIOR[:5]).fit(x, y, dates=dates)


def test_uniform_and_inverted_priors():
    uniform = apply_prior_mode(PRIOR, "uniform")
    inverted = apply_prior_mode(PRIOR, "inverted")
    for temp in (0.5, 1.0, 2.0):
        np.testing.assert_allclose(FeaturePriorTS(uniform, temperature=temp).get_penalty(), 1.0)
        real_pen = FeaturePriorTS(PRIOR, temperature=temp).get_penalty()
        inv_pen = FeaturePriorTS(inverted, temperature=temp).get_penalty()
        assert real_pen.argmin() == inv_pen.argmax() == PRIOR.argmax()
    for prior in (uniform, inverted):
        _, pred, n_test = _fit(prior)
        assert pred.shape == (n_test,) and np.isfinite(pred).all()


@pytest.mark.parametrize("name", ["ridge", "elasticnet", "lgbm"])
def test_baseline_models_fit_and_predict(name):
    x, y, _ = _panel()
    model = make_model(name, n_train_rows=len(x))
    model.fit(x[:300], y[:300])
    pred = model.predict(x[300:])
    assert pred.shape == (len(x) - 300,) and np.isfinite(pred).all()
