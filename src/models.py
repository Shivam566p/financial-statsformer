import argparse
from pathlib import Path
import time
import warnings

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNetCV, RidgeCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.backtest import evaluate_predictions
from src.data_loader import build_targets, fetch_market_data, load_config
from src.features import build_features
from src.priors import load_prior_vector
from src.statsformer_ts import StatsformerTS
from src.validation import PurgedWalkForwardSplit


def make_model(model_name: str, n_train_rows: int):
    """Return a fresh, regularized baseline model for one rolling fold."""
    if model_name == "ridge":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("model", RidgeCV(alphas=np.logspace(-1, 5, 13))),
        ])
    if model_name == "elasticnet":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("model", ElasticNetCV(
                l1_ratio=[0.1, 0.5, 0.9],
                alphas=np.logspace(-5, -1, 12),
                cv=TimeSeriesSplit(n_splits=3),
                max_iter=10_000,
                random_state=42,
            )),
        ])
    if model_name == "lgbm":
        min_child = min(50, max(10, n_train_rows // 20))
        return LGBMRegressor(
            n_estimators=200,
            learning_rate=0.03,
            max_depth=3,
            num_leaves=7,
            min_child_samples=min_child,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_alpha=1.0,
            reg_lambda=10.0,
            random_state=42,
            n_jobs=-1,
            verbosity=-1,
        )
    raise ValueError(f"Unknown model_name: {model_name}")


def run_walk_forward(
    panel: pd.DataFrame,
    feature_cols: list[str],
    model_name: str,
    train_window_days: int,
    test_window_days: int,
    purge_days: int,
    embargo_days: int,
    prior_scores: np.ndarray | None = None,
    statsformer_cfg: dict | None = None,
) -> tuple[pd.DataFrame, list[dict]]:
    """Run purged walk-forward CV and return (oos_df, fold_weight_records)."""
    splitter = PurgedWalkForwardSplit(
        train_window_days=train_window_days,
        test_window_days=test_window_days,
        purge_days=purge_days,
        embargo_days=embargo_days,
    )

    oos_chunks = []
    weight_records: list[dict] = []
    dates = panel["date"]

    t0 = time.perf_counter()
    for fold_id, (train_idx, test_idx) in enumerate(splitter.split(dates)):
        train_df = panel.iloc[train_idx]
        test_df = panel.iloc[test_idx]

        X_train = train_df[feature_cols]
        y_train = train_df["target_excess_ret"].to_numpy()
        X_test = test_df[feature_cols]

        if model_name == "statsformer":
            if prior_scores is None or statsformer_cfg is None:
                raise ValueError("statsformer requires prior_scores and statsformer_cfg.")
            model = StatsformerTS(
                prior_scores=prior_scores,
                temperatures=statsformer_cfg["temperatures"],
                epsilon=statsformer_cfg["epsilon"],
                inner_folds=statsformer_cfg["inner_folds"],
                purge_days=purge_days,
                embargo_days=embargo_days,
                meta_mode=statsformer_cfg["meta_mode"],
                base_learners=statsformer_cfg["base_learners"],
                random_state=42,
            )
            model.fit(X_train, y_train, dates=train_df["date"])
            preds = model.predict(X_test)
            weight_records.append(
                {
                    "fold": fold_id,
                    "test_start": test_df["date"].min(),
                    **model.meta_weights_,
                }
            )
        else:
            model = make_model(model_name, len(X_train))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                model.fit(X_train, y_train)
            preds = model.predict(X_test)

        chunk = test_df[["date", "ticker", "target_excess_ret"]].copy()
        chunk = chunk.rename(columns={"target_excess_ret": "y_true"})
        chunk["y_pred"] = preds
        chunk["fold"] = fold_id
        chunk["model"] = model_name
        oos_chunks.append(chunk)

    elapsed = time.perf_counter() - t0
    n_folds = len(oos_chunks)
    print(f"    -> {n_folds} folds in {elapsed:.2f}s ({elapsed / max(n_folds, 1):.3f}s/fold)")
    return pd.concat(oos_chunks, ignore_index=True), weight_records


def _run_suite(include_statsformer: bool) -> None:
    cfg = load_config()
    prices = fetch_market_data(cfg)
    targets = build_targets(prices, cfg)

    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    train_w = cfg.get("default_train_window", 504)
    test_w = cfg.get("test_window_days", 63)
    purge_d = cfg["horizon_days"]
    embargo_d = cfg["embargo_days"]
    vol_options = cfg.get("vol_overlay", {}).get("enabled_options", [False, True])
    model_names = (
        ["ridge", "elasticnet", "lgbm", "statsformer"]
        if include_statsformer
        else ["ridge", "elasticnet", "lgbm"]
    )
    sf_cfg = cfg.get("statsformer")

    summary_rows = []
    all_oos = []
    all_weights = []

    for high_dim in [False, True]:
        feats = build_features(prices, cfg["universe"], high_dim=high_dim)
        panel = (
            feats.merge(targets, on=["date", "ticker"], how="inner")
            .sort_values(["date", "ticker"])
            .reset_index(drop=True)
        )
        feature_cols = [
            c for c in panel.columns if c not in ("date", "ticker", "target_excess_ret")
        ]
        dim_label = "high_dim_51" if high_dim else "core_9"

        prior_vec = None
        if include_statsformer:
            cache_path = Path(sf_cfg["priors_dir"]) / f"{dim_label}.json"
            prior_vec = load_prior_vector(
                feature_cols=feature_cols,
                cache_path=cache_path,
                mode=sf_cfg.get("prior_mode", "real"),
            )

        for model_name in model_names:
            print(f"Running {model_name:11s} | {dim_label} | train={train_w}d, refit={test_w}d ...")
            oos, w_recs = run_walk_forward(
                panel=panel,
                feature_cols=feature_cols,
                model_name=model_name,
                train_window_days=train_w,
                test_window_days=test_w,
                purge_days=purge_d,
                embargo_days=embargo_d,
                prior_scores=prior_vec if model_name == "statsformer" else None,
                statsformer_cfg=sf_cfg if model_name == "statsformer" else None,
            )
            oos["feature_set"] = dim_label
            oos["train_window"] = train_w
            oos["refit_days"] = test_w
            all_oos.append(oos)

            for rec in w_recs:
                all_weights.append({"feature_set": dim_label, **rec})

            for use_vol in vol_options:
                metrics, _ = evaluate_predictions(
                    oos, prices, cfg, use_vol_overlay=use_vol
                )
                summary_rows.append({
                    "model": model_name,
                    "feature_set": dim_label,
                    "train_window": train_w,
                    "refit_days": test_w,
                    **metrics,
                })

    summary_df = pd.DataFrame(summary_rows)
    oos_df = pd.concat(all_oos, ignore_index=True)

    prefix = "phase3_comparison" if include_statsformer else "phase2_baselines"
    oos_name = "phase3_oos_predictions.parquet" if include_statsformer else "phase2_oos_predictions.parquet"
    summary_df.to_csv(results_dir / f"{prefix}.csv", index=False)
    oos_df.to_parquet(results_dir / oos_name, index=False)

    if all_weights:
        pd.DataFrame(all_weights).to_csv(
            results_dir / "phase3_statsformer_weights.csv", index=False
        )

    cols_to_show = [
        "model", "feature_set", "use_vol_overlay", "rank_ic_mean",
        "gross_sharpe", "net_sharpe_2bps", "net_sharpe_5bps", "ann_turnover", "gross_mdd",
    ]
    title = "Phase 3 Comparison (Baselines vs Statsformer)" if include_statsformer else "Phase 2 Baseline Results"
    print(f"\n=== {title} ===")
    print(summary_df[cols_to_show].to_string(index=False, float_format=lambda x: f"{x:.4f}"))


def run_phase2_baselines() -> None:
    _run_suite(include_statsformer=False)


def run_phase3_comparison() -> None:
    _run_suite(include_statsformer=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", type=int, choices=[2, 3], default=3)
    args = parser.parse_args()
    if args.phase == 2:
        run_phase2_baselines()
    else:
        run_phase3_comparison()