import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

from src.features import build_features
from src.priors import (
    FeaturePriorTS,
    apply_prior_mode,
    load_task_description,
    validate_prior_payload,
)
from src.statsformer_ts import (
    StatsformerTS,
    _penalty_to_col_divisor,
    make_purged_inner_splits,
)

TEST_UNIVERSE = ["SPY", "TLT", "USO", "UUP", "GLD", "HYG", "XLE", "XLK", "IWM"]


def _make_synthetic_prices(n_days: int = 120, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2021-01-04", periods=n_days)
    data = {
        t: 100.0 * np.cumprod(1.0 + rng.normal(0.0002, 0.01, size=n_days))
        for t in TEST_UNIVERSE
    }
    return pd.DataFrame(data, index=dates)


@pytest.mark.parametrize("task_name, high_dim", [("core_9", False), ("high_dim_51", True)])
def test_task_jsons_match_build_features_exactly(task_name: str, high_dim: bool):
    prices = _make_synthetic_prices(n_days=120)
    feats = build_features(prices, TEST_UNIVERSE, high_dim=high_dim)
    fcols = [c for c in feats.columns if c not in ("date", "ticker")]
    task_doc = load_task_description(task_name)
    json_cols = list(task_doc["notes"]["feature_descriptions"].keys())
    assert json_cols == fcols


def test_prior_validation_and_modes():
    cols = ["a", "b", "c"]
    valid = {"scores": {"a": 0.1, "b": 0.5, "c": 0.9}}
    cleaned = validate_prior_payload(valid, cols)
    assert cleaned == {"a": 0.1, "b": 0.5, "c": 0.9}

    with pytest.raises(ValueError):
        validate_prior_payload({"scores": {"a": 0.1, "b": 0.5}}, cols)
    with pytest.raises(ValueError):
        validate_prior_payload({"scores": {"a": 0.1, "b": 1.5, "c": 0.5}}, cols)
    with pytest.raises(ValueError):
        validate_prior_payload({"scores": {"a": -0.1, "b": 0.5, "c": 0.5}}, cols)

    vec = np.array([0.1, 0.5, 0.9])
    assert np.allclose(apply_prior_mode(vec, "uniform"), np.ones(3))
    inv = apply_prior_mode(vec, "inverted")
    assert np.allclose(inv, np.array([0.9, 0.5, 0.1]))
    shuf = apply_prior_mode(vec, "shuffled", seed=7)
    assert np.allclose(np.sort(shuf), np.sort(vec))


def test_weighted_ridge_matches_direct_closed_form():
    rng = np.random.default_rng(123)
    X = rng.normal(size=(80, 6))
    y = rng.normal(size=80)
    prior_scores = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    penalty = FeaturePriorTS(prior_scores, temperature=1.0, epsilon=0.05).get_penalty(
        normalize="mean"
    )
    alpha = 2.5

    div = _penalty_to_col_divisor("weighted_ridge", penalty)
    model = Ridge(alpha=alpha, fit_intercept=False).fit(X / div, y)
    beta_from_scaled = model.coef_ / div

    beta_exact = np.linalg.solve(X.T @ X + alpha * np.diag(penalty), X.T @ y)
    assert np.allclose(beta_from_scaled, beta_exact, rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("train_window_days", [63, 126, 504])
def test_purged_inner_splits_gap_and_no_overlap(train_window_days: int):
    dates = pd.bdate_range("2020-01-02", periods=train_window_days)
    panel_dates = np.repeat(dates.to_numpy(), 3)
    unique_dates = np.unique(panel_dates)

    purge_d, embargo_d = 5, 5
    splits = make_purged_inner_splits(
        panel_dates, n_splits=5, purge_days=purge_d, embargo_days=embargo_d
    )
    assert len(splits) >= 3

    for tr_idx, va_idx in splits:
        assert len(np.intersect1d(tr_idx, va_idx)) == 0
        tr_max = panel_dates[tr_idx].max()
        va_min = panel_dates[va_idx].min()
        assert tr_max < va_min
        gap = int(np.searchsorted(unique_dates, va_min)) - int(
            np.searchsorted(unique_dates, tr_max)
        ) - 1
        assert gap >= purge_d + embargo_d


def test_statsformer_fit_predict_smoke():
    rng = np.random.default_rng(42)
    n_days, n_tickers, p = 90, 5, 6
    dates = np.repeat(pd.bdate_range("2022-01-03", periods=n_days).to_numpy(), n_tickers)
    X = rng.normal(size=(n_days * n_tickers, p))
    y = 0.01 * X[:, 0] - 0.005 * X[:, 1] + rng.normal(0.0, 0.02, size=n_days * n_tickers)
    prior_scores = np.array([0.9, 0.8, 0.2, 0.1, 0.0, 0.3])

    model = StatsformerTS(
        prior_scores=prior_scores,
        temperatures=[0.0, 0.5, 1.0, 2.0],
        epsilon=0.05,
        inner_folds=5,
        purge_days=5,
        embargo_days=5,
        meta_mode="nonneg_simplex",
    )
    model.fit(X, y, dates=dates)
    preds = model.predict(X[:20])

    assert preds.shape == (20,)
    assert np.all(np.isfinite(preds))
    weights = np.array(list(model.meta_weights_.values()))
    assert np.all(weights >= -1e-12)
    assert np.isclose(weights.sum(), 1.0, atol=1e-6)

@pytest.mark.parametrize("task_name", ["core_9", "high_dim_51"])
def test_prior_metadata_hashes_match_files_on_disk(task_name: str):
    import json
    from pathlib import Path

    from src.priors import metadata_path, text_sha256

    cache = Path("data/priors_cache")
    meta = json.loads(metadata_path(cache / f"{task_name}.json").read_text(encoding="utf-8"))
    assert meta["prior_file"] == f"{task_name}.json"
    assert meta["prompt_file"] == f"prompt_{task_name}.txt"
    assert meta["prompt_sha256"] == text_sha256(cache / meta["prompt_file"])
    assert meta["prior_sha256"] == text_sha256(cache / meta["prior_file"])


def test_metadata_hash_ignores_line_endings_and_writer_records_provenance(tmp_path):
    import json

    from src.priors import text_sha256, write_prior_metadata

    unix, windows = tmp_path / "unix.txt", tmp_path / "windows.txt"
    unix.write_bytes(b"line one\nline two\n")
    windows.write_bytes(b"line one\r\nline two\r\n")
    assert text_sha256(unix) == text_sha256(windows)

    prior = tmp_path / "toy.json"
    prior.write_text('{"scores": {"a": 0.5}}', encoding="utf-8")
    out = write_prior_metadata(prior, unix, model_id="model-x", temperature=0.0,
                               generated_at_utc="2026-01-01T00:00:00+00:00", n_samples=5)
    assert out.name == "toy.meta.json"
    meta = json.loads(out.read_text(encoding="utf-8"))
    assert meta["prompt_sha256"] == text_sha256(unix)
    assert (meta["model_id"], meta["n_samples"]) == ("model-x", 5)
