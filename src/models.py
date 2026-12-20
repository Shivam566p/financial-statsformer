from pathlib import Path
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
from src.validation import PurgedWalkForwardSplit


def make_model(model_name: str, n_train_rows: int):
    # Return a fresh, regularized baseline model for one rolling fold.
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
        # Intentionally shallow & regularized for low signal-to-noise daily returns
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
) -> pd.DataFrame:
    # Run purged walk-forward CV and collect strictly OOS predictions.
    splitter = PurgedWalkForwardSplit(
        train_window_days=train_window_days,
        test_window_days=test_window_days,
        purge_days=purge_days,
        embargo_days=embargo_days,
    )

    oos_chunks = []
    dates = panel["date"]
    for fold_id, (train_idx, test_idx) in enumerate(splitter.split(dates)):
        train_df = panel.iloc[train_idx]
        test_df = panel.iloc[test_idx]

        X_train = train_df[feature_cols]
        y_train = train_df["target_excess_ret"].to_numpy()
        X_test = test_df[feature_cols]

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

    return pd.concat(oos_chunks, ignore_index=True)


def run_phase2_baselines() -> None:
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

    summary_rows = []
    all_oos = []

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

        for model_name in ["ridge", "elasticnet", "lgbm"]:
            print(f"Running {model_name:10s} | {dim_label} | train={train_w}d, refit={test_w}d ...")
            oos = run_walk_forward(
                panel=panel,
                feature_cols=feature_cols,
                model_name=model_name,
                train_window_days=train_w,
                test_window_days=test_w,
                purge_days=purge_d,
                embargo_days=embargo_d,
            )
            oos["feature_set"] = dim_label
            oos["train_window"] = train_w
            oos["refit_days"] = test_w
            all_oos.append(oos)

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

    summary_df.to_csv(results_dir / "phase2_baselines.csv", index=False)
    oos_df.to_parquet(results_dir / "phase2_oos_predictions.parquet", index=False)

    cols_to_show = [
        "model", "feature_set", "use_vol_overlay", "rank_ic_mean",
        "gross_sharpe", "net_sharpe_2bps", "net_sharpe_5bps", "ann_turnover", "gross_mdd",
    ]
    print("\n=== Phase 2 Baseline Results ===")
    print(summary_df[cols_to_show].to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    run_phase2_baselines()