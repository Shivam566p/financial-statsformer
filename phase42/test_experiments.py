"""Regression tests for follow-up controls and frozen price validation."""

from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import sys
import warnings
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from phase41.data import prior
from phase41.models import prepare, predict, tuned
from src.features import build_features
from .forward import nyse_sessions, verify_extension, verify_trading_sessions
from .models import (PHASE41_RIDGE_GRID, RIDGE_GRID, SCREEN_SIZE, block_inverted, block_shuffled,
                     coefficient_metrics, coordinates, divisor, planted_feature, screened,
                     selected_features, shared_columns, stacked, with_redundancy)
from .models import tuned as wide_tuned
from .run import job, jobs, lightgbm_fit
from .summarize import comparison, regime_contrast


class FollowupTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(27)
        self.x = rng.normal(size=(100, 3, 20))
        self.v = rng.normal(size=(8, 3, 20))
        self.y = .02 * self.x[..., 0] + rng.normal(0, .001, size=(100, 3))
        self.prior = np.linspace(.05, .95, 20)
        self.cfg = dict(horizon_days=5, embargo_days=5,
                        statsformer=dict(temperatures=[0., .5, 1., 2.], inner_folds=5, epsilon=.05))
        self.options = dict(bootstrap_draws=100, bootstrap_seed=30, bootstrap_block_len=10,
                            event_windows={"shock": ("2025-01-11", "2025-01-21")})

    def test_fixed_uniform_matches_phase41_solver(self):
        prepared = prepare(self.x, self.y, self.v, 10)
        div = divisor("ridge", np.ones(20), 1., .05)
        pred, coef, log = coordinates("ridge", prepared, div, PHASE41_RIDGE_GRID)
        expected, reference = tuned("ridge", prepared, div)
        np.testing.assert_allclose(pred, expected, atol=1e-14)
        self.assertEqual(log["alpha"], reference["alpha"])
        self.assertEqual(coef.shape, (20,))

    def test_full_stack_matches_phase41(self):
        expected, _ = predict(self.x, self.y, self.v, self.prior, self.cfg)
        actual, _, _ = stacked(self.x, self.y, self.v, self.prior, self.cfg, True, PHASE41_RIDGE_GRID)
        no_safeguard, _, _ = stacked(self.x, self.y, self.v, self.prior, self.cfg, False)
        np.testing.assert_allclose(expected, actual, atol=1e-13)
        self.assertTrue(np.isfinite(no_safeguard).all())

    def test_wide_ridge_grid_extends_phase41_and_keeps_other_grids(self):
        self.assertEqual(RIDGE_GRID.max(), 1e7)
        self.assertEqual(RIDGE_GRID.min(), .1)
        # Every Phase 4.1 value is still on the grid; only stronger penalties are added.
        self.assertTrue(np.isin(np.round(np.log10(PHASE41_RIDGE_GRID), 9),
                                np.round(np.log10(RIDGE_GRID), 9)).all())
        prepared = prepare(self.x, self.y, self.v, 10)
        for family in ("lasso", "elasticnet"):
            ones = np.ones(20)
            new, log = wide_tuned(family, prepared, ones)
            old, reference = tuned(family, prepared, ones)
            np.testing.assert_allclose(new, old, atol=1e-14)
            self.assertEqual(log["alpha"], reference["alpha"])

    def test_wide_ridge_grid_reaches_near_null_on_pure_noise(self):
        rng = np.random.default_rng(5)
        x = rng.normal(size=(300, 15, 9))
        y = rng.normal(0, .03, size=(300, 15))
        prepared = prepare(x, y, x[:5], 10)
        _, log = wide_tuned("ridge", prepared, np.ones(9))
        _, old = tuned("ridge", prepared, np.ones(9))
        self.assertGreater(log["alpha"], 1e5)
        self.assertEqual(old["alpha"], 1e5)
        self.assertIn(log["grid_edge"], (0, 1))

    def test_short_history_keeps_phase41_fallback(self):
        prepared = prepare(self.x[:25], self.y[:25], self.v, 10)
        _, log = wide_tuned("ridge", prepared, np.ones(20))
        self.assertEqual((log["alpha"], log["tuning_splits"], log["grid_edge"]), (100., 0, 0))

    def test_block_shuffle_stays_within_blocks(self):
        names = [f"etf_{i}" for i in range(15)] + [f"mkt_{i}" for i in range(36)]
        values = np.r_[np.linspace(.25, .62, 14), 0., np.zeros(36)]
        score_map = dict(zip(names, values))
        shared = np.r_[np.zeros(15, bool), np.ones(36, bool)]
        for seed in range(20):
            shuffled = block_shuffled(score_map, names, seed, shared)
            np.testing.assert_array_equal(np.sort(shuffled[:15]), np.sort(values[:15]))
            np.testing.assert_array_equal(shuffled[15:], 0.)
        self.assertFalse(np.array_equal(block_shuffled(score_map, names, 0, shared)[:15], values[:15]))

    def test_block_shuffle_matches_phase41_without_shared_columns(self):
        names = [f"f{i}" for i in range(9)]
        score_map = dict(zip(names[::-1], np.linspace(.3, .6, 9)))
        for seed in range(10):
            np.testing.assert_array_equal(block_shuffled(score_map, names, seed, np.zeros(9, bool)),
                                          prior(score_map, names, "shuffled", seed))

    def test_shared_columns_identify_the_36_macro_features(self):
        universe = ["SPY", "QQQ", "IWM", "TLT", "HYG", "GLD", "USO", "UUP", "XLF",
                    "XLK", "XLE", "XLV", "SMH", "ITA", "XBI"]
        rng = np.random.default_rng(11)
        dates = pd.bdate_range("2020-01-01", periods=200)
        prices = pd.DataFrame(100*np.cumprod(1+rng.normal(0, .01, (200, 15)), axis=0),
                              index=dates, columns=universe)
        u = sorted(universe)
        feats = build_features(prices, u, high_dim=True).set_index(["date", "ticker"]).sort_index()
        x = feats.to_numpy().reshape(-1, len(u), feats.shape[1])
        mask = shared_columns(x)
        macro = [c.startswith(("mkt_", "spread_", "corr_spy_")) for c in feats.columns]
        self.assertEqual(mask.sum(), 36)
        np.testing.assert_array_equal(mask, macro)

    def test_correlation_selection_is_training_only(self):
        indices = selected_features(self.x, self.y, "correlation", self.prior, -1, 3)
        self.assertIn(0, indices)
        first, _ = screened(self.x, self.y, self.v, 10, "correlation", self.prior, -1, 3)
        second, _ = screened(self.x, self.y, self.v * 100, 10, "correlation", self.prior, -1, 3)
        for (a, y1), (b, y2) in zip(first[1], second[1]):
            np.testing.assert_array_equal(a[0], b[0])
            np.testing.assert_array_equal(y1, y2)

    def test_redundancy_preserves_original_features(self):
        rng = np.random.default_rng(31)
        panel = rng.normal(size=(25, 3, 51))
        extended = with_redundancy(panel)
        np.testing.assert_array_equal(panel, extended[..., :51])
        self.assertEqual(extended.shape[-1], 66)
        self.assertGreater(np.corrcoef(extended[..., 0].ravel(), extended[..., 51].ravel())[0, 1], .999)
        info = coefficient_metrics(np.zeros(51), panel, range(51), np.ones(51))
        self.assertEqual(info["nonzero_1e10"], 0)
        self.assertTrue(np.isnan(info["selected_mean_abs_corr"]))

    def test_frozen_prefix_rejects_revisions_and_duplicate_dates(self):
        frame = pd.DataFrame({"SPY": [100., 101., 102.], "^IRX": [4., 4., 4.]},
                             index=pd.date_range("2025-01-01", periods=3))
        pd.testing.assert_frame_equal(verify_extension(frame.iloc[:2], frame), frame)
        changed = frame.copy()
        changed.iloc[0, 0] = 99
        with self.assertRaisesRegex(ValueError, "changes the frozen"):
            verify_extension(frame.iloc[:2], changed)
        with self.assertRaisesRegex(ValueError, "unique"):
            verify_extension(frame.iloc[:2], pd.concat([frame, frame.iloc[-1:]]))

    def test_forward_calendar_checks_gaps_non_sessions_and_declared_cutoff(self):
        base = pd.DatetimeIndex(["2024-07-02"])
        sessions = pd.DatetimeIndex(["2024-07-03", "2024-07-05", "2024-07-08"])

        def expected(start, end):
            return sessions[(sessions >= start) & (sessions <= end)]

        pd.testing.assert_index_equal(
            verify_trading_sessions(base, base.append(sessions), sessions=expected), sessions)
        with self.assertRaisesRegex(ValueError, "Missing sessions .*2024-07-05"):
            verify_trading_sessions(base, base.append(sessions.delete(1)), sessions=expected)
        with self.assertRaisesRegex(ValueError, "Unexpected dates .*2024-07-04"):
            extra = pd.DatetimeIndex(["2024-07-04"])
            verify_trading_sessions(base, base.append(sessions).append(extra).sort_values(),
                                    sessions=expected)
        with self.assertRaisesRegex(ValueError, "Missing sessions .*2024-07-08"):
            verify_trading_sessions(base, base.append(sessions[:2]), through="2024-07-08",
                                    sessions=expected)
        with self.assertRaisesRegex(ValueError, "extend beyond"):
            verify_trading_sessions(base, base.append(sessions), through="2024-07-05",
                                    sessions=expected)

    @unittest.skipUnless(find_spec("exchange_calendars"), "exchange-calendars is unavailable")
    def test_real_xnys_holiday_calendar(self):
        expected = pd.DatetimeIndex(["2024-07-03", "2024-07-05", "2024-07-08"])
        actual = nyse_sessions(pd.Timestamp("2024-07-03"), pd.Timestamp("2024-07-08"))
        pd.testing.assert_index_equal(actual, expected)

    @unittest.skipUnless(find_spec("lightgbm"), "LightGBM is unavailable")
    def test_lightgbm_fits_with_the_purged_training_interface(self):
        names = [f"feature_{i}" for i in range(self.x.shape[-1])]
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message="X does not have valid feature names")
            predictions, coefs, info = lightgbm_fit(self.x, self.y, self.v, 10, names)
        self.assertTrue(np.isfinite(predictions).all())
        self.assertEqual(len(predictions), self.v.shape[0]*self.v.shape[1])
        self.assertIsNone(coefs)
        self.assertIn(info["n_estimators"], (100, 200))

    def test_lightgbm_passes_the_same_named_columns_to_every_prediction(self):
        columns = [f"feature_{i}" for i in range(self.x.shape[-1])]
        checked = []

        class NamedRegressor:
            def __init__(self, **kwargs):
                pass

            def fit(self, x, y):
                self.columns = x.columns.tolist()
                self.mean = y.mean()

            def predict(self, x, *, validate_features):
                checked.append(x.columns.tolist())
                if self.columns != x.columns.tolist() or not validate_features:
                    raise AssertionError("Inconsistent LightGBM feature names")
                return np.full(len(x), self.mean)

        with patch.dict(sys.modules, {"lightgbm": SimpleNamespace(LGBMRegressor=NamedRegressor)}):
            lightgbm_fit(self.x, self.y, self.v, 10, columns)
        self.assertEqual(checked, [columns] * 13)

    def test_screen_job_uses_unit_penalties_for_all_selectors(self):
        rng = np.random.default_rng(42)
        dates = pd.date_range("2024-01-02", periods=130, freq="B", name="date")
        tickers = ["A", "B", "C"]
        names = [f"f{i}" for i in range(20)]
        panel = rng.normal(size=(125, 3, 20))
        truth = .02*panel[..., 0] + rng.normal(0, .001, size=(125, 3))
        prices = pd.DataFrame(100*np.cumprod(1+rng.normal(0, .01, size=(130, 3)), axis=0),
                              index=dates, columns=tickers).assign(**{"^IRX": 4.})
        cfg = dict(self.cfg, universe=tickers, default_train_window=100)
        synthetic = (dates[:125], panel, truth, names, dict(zip(names, self.prior)))
        with TemporaryDirectory(dir=".") as scratch, patch(
                "phase42.run.inputs", return_value=(cfg, prices)), patch(
                "phase42.run.panel", return_value=synthetic), patch(
                "phase42.run.coordinates", wraps=coordinates) as fit_model:
            for mode, seed in (("llm", -1), ("correlation", -1), ("random", 0)):
                spec = ("high_dim_51", "screen", "ridge", mode, seed, 63, 100)
                (Path(scratch)/"_".join(map(str, spec))).mkdir()
                job((Path(scratch), Path("unused.parquet"), spec))
            self.assertEqual(fit_model.call_count, 3)
            for call in fit_model.call_args_list:
                np.testing.assert_array_equal(call.args[2], np.ones(SCREEN_SIZE))

    def test_pairing_rejects_missing_dates_and_regimes_keep_event_dates(self):
        dates = pd.date_range("2025-01-01", periods=150)
        rng = np.random.default_rng(43)
        a = pd.DataFrame({"net": rng.normal(0, .01, len(dates))}, index=dates)
        b = a.copy()
        b.loc["2025-01-11":"2025-01-21", "net"] += .001
        l = pd.DataFrame({"daily_mse": np.repeat(.02, len(dates))}, index=dates)
        with self.assertRaisesRegex(ValueError, "Calendar mismatch"):
            comparison("test", (a, l), (b.iloc[1:], l), self.options)
        row = next(regime_contrast("test", b, a, self.options))
        self.assertEqual(row["days"], 11)
        self.assertAlmostEqual(row["excess_vs_calm_bps"], 10.)

    def test_block_inversion_stays_within_blocks_and_matches_phase41(self):
        names = [f"etf_{i}" for i in range(15)] + [f"mkt_{i}" for i in range(36)]
        values = np.r_[np.linspace(.25, .62, 14), 0., np.zeros(36)]
        shared = np.r_[np.zeros(15, bool), np.ones(36, bool)]
        inverted = block_inverted(dict(zip(names, values)), names, shared)
        np.testing.assert_allclose(inverted[:15], values[:15].min() + values[:15].max() - values[:15])
        np.testing.assert_array_equal(inverted[15:], 0.)
        core = [f"f{i}" for i in range(9)]
        score_map = dict(zip(core[::-1], np.linspace(.3, .6, 9)))
        np.testing.assert_allclose(block_inverted(score_map, core, np.zeros(9, bool)),
                                   prior(score_map, core, "inverted", -1))

    def test_screens_draw_only_from_per_asset_features(self):
        rng = np.random.default_rng(3)
        per_asset = rng.normal(size=(60, 4, 10))
        macro = np.repeat(rng.normal(size=(60, 1, 5)), 4, axis=1)
        x = np.concatenate([per_asset, macro], axis=-1)
        y = rng.normal(size=(60, 4))
        scores = np.r_[np.zeros(10), np.ones(5)]
        for rule, seed in (("random", 0), ("random", 7), ("correlation", -1), ("llm", -1)):
            chosen = selected_features(x, y, rule, scores, seed, SCREEN_SIZE)
            self.assertEqual(len(chosen), SCREEN_SIZE)
            self.assertTrue((chosen < 10).all())
        self.assertFalse(np.array_equal(selected_features(x, y, "random", scores, 0, SCREEN_SIZE),
                                        selected_features(x, y, "random", scores, 1, SCREEN_SIZE)))
        with self.assertRaisesRegex(ValueError, "budget"):
            selected_features(x, y, "random", scores, 0, 11)

    def test_planted_feature_has_requested_correlation(self):
        rng = np.random.default_rng(8)
        y = rng.normal(size=(4000, 15))
        z = planted_feature(y, .10)
        s = y - y.mean(axis=1, keepdims=True)
        corr = np.corrcoef(z.ravel(), (s / s.std(axis=1, keepdims=True)).ravel())[0, 1]
        self.assertAlmostEqual(corr, .10, delta=.01)
        np.testing.assert_array_equal(z, planted_feature(y, .10))
        np.testing.assert_allclose(planted_feature(y + 5, .10), z, atol=1e-12)

    def test_demeaned_target_and_planted_job(self):
        rng = np.random.default_rng(42)
        dates = pd.date_range("2024-01-02", periods=130, freq="B", name="date")
        tickers = ["A", "B", "C"]
        names = [f"f{i}" for i in range(20)]
        panel = rng.normal(size=(125, 3, 20))
        truth = .02*panel[..., 0] + rng.normal(0, .001, size=(125, 3)) + .5
        prices = pd.DataFrame(100*np.cumprod(1+rng.normal(0, .01, size=(130, 3)), axis=0),
                              index=dates, columns=tickers).assign(**{"^IRX": 4.})
        cfg = dict(self.cfg, universe=tickers, default_train_window=100)
        synthetic = (dates[:125], panel, truth, names, dict(zip(names, self.prior)))
        with TemporaryDirectory(dir=".") as scratch, patch(
                "phase42.run.inputs", return_value=(cfg, prices)), patch(
                "phase42.run.panel", return_value=synthetic):
            out = {}
            for target in ("raw", "demeaned"):
                spec = ("high_dim_51", "planted", "ridge", "real", 10, 63, 100)
                root = Path(scratch)/target
                (root/"_".join(map(str, spec))).mkdir(parents=True)
                job((root, Path("unused.parquet"), spec, target))
                run_dir = root/"_".join(map(str, spec))
                out[target] = [pd.read_csv(run_dir/f"{item}.csv", index_col=0)
                               for item in ("loss", "forecast", "daily")]
                folds = pd.read_csv(run_dir/"folds.csv")
                self.assertIn("planted_signal", folds.selected_features.iloc[0])
            loss, forecast, daily = out["demeaned"]
            centered = forecast.to_numpy() - forecast.to_numpy().mean(axis=1, keepdims=True)
            demeaned_truth = truth[-len(forecast):] - truth[-len(forecast):].mean(axis=1, keepdims=True)
            np.testing.assert_allclose(loss.daily_mse, np.mean((centered - demeaned_truth)**2, axis=1))
            # Rank IC does not depend on the daily level of the target.
            from phase41.portfolio import ic
            np.testing.assert_allclose(loss.rank_ic, ic(forecast, truth[-len(forecast):]), equal_nan=True)
            self.assertEqual(len(daily), len(out["raw"][2]))
            with self.assertRaisesRegex(ValueError, "Unknown target"):
                job((Path(scratch), Path("unused.parquet"), spec, "levels"))

    def test_registry_unique_and_matched(self):
        schedule = list(jobs(49, True, False))
        self.assertEqual(len(schedule), len(set(schedule)))
        self.assertEqual(sum(spec[3] == "shuffled" for spec in schedule), 4*49)
        self.assertEqual(sum(spec[5] == 21 for spec in schedule), 4)
        self.assertEqual(sum(spec[3] == "random" for spec in schedule), 49)
        self.assertEqual(sum(spec[1] == "planted" for spec in schedule), 10)


if __name__ == "__main__":
    unittest.main()
