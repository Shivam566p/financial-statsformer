from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.backtest import evaluate_predictions
from src.data_loader import build_targets, fetch_market_data, load_config
from src.features import build_features
from src.models import run_walk_forward
from src.statsformer_ts import StatsformerTS
from src.validation import PurgedWalkForwardSplit


def load_cached_prior(feature_set: str, cache_dir: str | Path = "data/priors_cache") -> dict[str, float]:
    """Load frozen LLM feature relevance scores from data/priors_cache/<feature_set>.json."""
    path = Path(cache_dir) / f"{feature_set}.json"
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    scores = payload["scores"] if isinstance(payload, dict) and "scores" in payload else payload
    return {str(k): float(v) for k, v in scores.items()}


def corrupt_prior(
    scores: dict[str, float],
    mode: str,
    seed: int | None = None,
) -> dict[str, float]:
    """Apply controlled prior perturbations while preserving feature keys.

    - real: exact frozen scores
    - uniform: every feature receives the mean score (zero variance)
    - shuffled: deterministic permutation preserving the exact multiset of scores
    - inverted: symmetric reflection (max + min - v), reversing ranks and keeping ties tied
    """
    keys = list(scores.keys())
    vals = np.array([float(scores[k]) for k in keys], dtype=float)

    if mode == "real":
        out = vals
    elif mode == "uniform":
        out = np.full_like(vals, float(np.mean(vals)))
    elif mode == "shuffled":
        if seed is None:
            raise ValueError("seed must be provided when mode='shuffled'")
        rng = np.random.default_rng(int(seed))
        out = rng.permutation(vals)
    elif mode == "inverted":
        out = float(vals.max() + vals.min()) - vals
    else:
        raise ValueError(f"Unknown prior_mode: {mode!r}")

    return {k: float(v) for k, v in zip(keys, out)}


def build_feature_panel(
    prices: pd.DataFrame,
    cfg: dict[str, Any],
    feature_set: str,
) -> tuple[pd.DataFrame, list[str]]:
    """Build aligned (panel, feature_cols) DataFrame matching Phase 3.

    # CHECK HOOK 1: Verify this join matches src/models.py exactly (index/columns/dropna).
    """
    high_dim = feature_set == "high_dim_51"
    universe = cfg["universe"]

    feats = build_features(prices, universe, high_dim=high_dim)
    targets = build_targets(prices, cfg)

    
    f_df = feats.reset_index() if not {"date", "ticker"}.issubset(feats.columns) else feats.copy()
    if isinstance(targets, pd.Series):
        t_df = targets.rename("y_true").reset_index()
    else:
        t_df = targets.reset_index() if not {"date", "ticker"}.issubset(targets.columns) else targets.copy()

    # Standardize target column name to 'y_true'
    if "target_excess_ret" in t_df.columns:
        t_df["y_true"] = t_df["target_excess_ret"].astype(float)
    elif "y_true" not in t_df.columns:
        target_candidates = [c for c in t_df.columns if c not in ("date", "ticker")]
        t_df = t_df.rename(columns={target_candidates[0]: "y_true"})

    f_df["date"] = pd.to_datetime(f_df["date"])
    t_df["date"] = pd.to_datetime(t_df["date"])

    feature_cols = [c for c in f_df.columns if c not in ("date", "ticker")]
    panel = f_df.merge(t_df[["date", "ticker", "y_true"]], on=["date", "ticker"], how="inner")
    panel = panel.dropna(subset=feature_cols + ["y_true"]).sort_values(["date", "ticker"]).reset_index(drop=True)
    panel["target_excess_ret"] = panel["y_true"]
    return panel, feature_cols


def run_statsformer_prior_wf(
    panel: pd.DataFrame,
    feature_cols: list[str],
    prior_scores: dict[str, float],
    cfg: dict[str, Any],
    feature_set: str,
    prior_mode: str,
    seed: int | None,
    train_window_days: int,
    test_window_days: int,
    purge_days: int,
    embargo_days: int,
    min_test_date: str | None = None,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Run purged walk-forward CV for StatsformerTS with a specified prior dict."""
    sf_cfg = cfg.get("statsformer", {})
    temperatures = sf_cfg.get("temperatures", [0.0, 0.5, 1.0, 2.0])
    epsilon = float(sf_cfg.get("epsilon", 0.05))
    inner_folds = int(sf_cfg.get("inner_folds", 5))
    meta_mode = str(sf_cfg.get("meta_mode", "nonneg_simplex"))

    
    ordered_priors = np.array([float(prior_scores[c]) for c in feature_cols], dtype=float)

    splitter = PurgedWalkForwardSplit(
        train_window_days=train_window_days,
        test_window_days=test_window_days,
        purge_days=purge_days,
        embargo_days=embargo_days,
    )

    pred_chunks: list[pd.DataFrame] = []
    weight_records: list[dict[str, Any]] = []

    
    for fold_idx, (train_idx, test_idx) in enumerate(splitter.split(panel["date"])):
        tr = panel.iloc[train_idx]
        te = panel.iloc[test_idx]

        if min_test_date is not None and pd.to_datetime(te["date"].max()) < pd.to_datetime(min_test_date):
            continue

        X_tr = tr[feature_cols].to_numpy(dtype=float)
        y_tr = tr["y_true"].to_numpy(dtype=float)
        X_te = te[feature_cols].to_numpy(dtype=float)

        model = StatsformerTS(
            prior_scores=ordered_priors,
            temperatures=temperatures,
            epsilon=epsilon,
            inner_folds=inner_folds,
            purge_days=purge_days,
            embargo_days=embargo_days,
            meta_mode=meta_mode,
            random_state=42,
        )

        
        try:
            model.fit(X_tr, y_tr, dates=tr["date"].to_numpy())
        except TypeError:
            model.fit(X_tr, y_tr)

        y_pred = np.asarray(model.predict(X_te), dtype=float).ravel()

        chunk = te[["date", "ticker", "y_true"]].copy()
        chunk["y_pred"] = y_pred
        chunk["fold"] = fold_idx
        chunk["model"] = f"statsformer_{prior_mode}"
        chunk["feature_set"] = feature_set
        chunk["prior_mode"] = prior_mode
        chunk["seed"] = -1 if seed is None else int(seed)
        chunk["train_window"] = train_window_days
        chunk["refit_days"] = test_window_days
        pred_chunks.append(chunk)

        rec: dict[str, Any] = {
            "feature_set": feature_set,
            "prior_mode": prior_mode,
            "seed": -1 if seed is None else int(seed),
            "train_window": train_window_days,
            "fold": fold_idx,
            "test_start": pd.to_datetime(te["date"].min()).strftime("%Y-%m-%d"),
        }
        
        # StatsformerTS keeps its weights in meta_weights_ (dict)
        weights_dict = getattr(model, "meta_weights_dict_", None)
        if not isinstance(weights_dict, dict):
            weights_dict = getattr(model, "meta_weights_", None)
        if isinstance(weights_dict, dict) and weights_dict:
            for k, v in weights_dict.items():
                rec[str(k)] = float(v)
        else:
            w_arr = getattr(model, "meta_weights_", getattr(model, "weights_", None))
            labels = getattr(model, "candidate_labels_", getattr(model, "model_names_", None))
            if w_arr is not None and labels is not None:
                for lbl, val in zip(labels, w_arr):
                    rec[str(lbl)] = float(val)
        weight_records.append(rec)

    preds_df = pd.concat(pred_chunks, ignore_index=True) if pred_chunks else pd.DataFrame()
    return preds_df, weight_records


def compute_daily_ic(preds_df: pd.DataFrame) -> pd.DataFrame:
    """Compute cross-sectional Spearman Rank IC per day, flagging constant-prediction days."""
    rows: list[dict[str, Any]] = []
    for dt, grp in preds_df.groupby("date", sort=True):
        y_t = grp["y_true"].to_numpy(dtype=float)
        y_p = grp["y_pred"].to_numpy(dtype=float)
        is_const = (len(y_p) < 3) or (np.nanstd(y_p) < 1e-12) or (np.nanstd(y_t) < 1e-12)
        if is_const:
            ic = np.nan
        else:
            ic = float(spearmanr(y_p, y_t, nan_policy="omit").statistic)
        rows.append({"date": pd.to_datetime(dt), "daily_rank_ic": ic, "is_constant_pred": bool(is_const)})
    return pd.DataFrame(rows)


def extract_return_and_turnover_cols(daily_df: pd.DataFrame) -> tuple[str, str]:
    """Identify gross return and turnover columns returned by evaluate_predictions()."""
    ret_col = next((c for c in ("gross_ret", "gross_return", "ret_gross", "portfolio_ret") if c in daily_df.columns), None)
    to_col = next((c for c in ("turnover", "daily_turnover", "one_way_turnover") if c in daily_df.columns), None)
    if ret_col is None or to_col is None:
        raise KeyError(
            f"Could not find gross_ret/turnover columns in daily_df: {list(daily_df.columns)}. "
            "Update extract_return_and_turnover_cols() in src/sweeps.py."
        )
    return ret_col, to_col


def ann_sharpe(ret: np.ndarray | pd.Series, periods_per_year: int = 252) -> float:
    arr = np.asarray(ret, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) < 2:
        return float("nan")
    sd = float(np.std(arr, ddof=1))
    if sd < 1e-12:
        return 0.0
    return float(np.sqrt(periods_per_year) * np.mean(arr) / sd)


def max_drawdown(ret: np.ndarray | pd.Series) -> float:
    arr = np.nan_to_num(np.asarray(ret, dtype=float), nan=0.0)
    equity = np.cumprod(1.0 + arr)
    peak = np.maximum.accumulate(equity)
    dd = equity / np.where(peak > 0, peak, 1.0) - 1.0
    return float(np.min(dd)) if len(dd) else float("nan")


def compute_cost_curve_for_series(
    gross_ret: pd.Series,
    turnover: pd.Series,
    bps_grid: list[float],
    meta: dict[str, Any],
    turnover_cost_scale: float = 1.0,
) -> tuple[list[dict[str, Any]], float]:
    """Evaluate net Sharpe, drag, and MDD across bps_grid; estimate breakeven bps."""
    rows: list[dict[str, Any]] = []
    g_sharpe = ann_sharpe(gross_ret)
    ann_to = float(np.nanmean(turnover) * 252.0)

    pts: list[tuple[float, float]] = []
    for bps in bps_grid:
        drag = turnover_cost_scale * turnover * (float(bps) / 10000.0)
        net_ret = gross_ret - drag
        n_sharpe = ann_sharpe(net_ret)
        pts.append((float(bps), n_sharpe))
        rows.append(
            {
                **meta,
                "bps": float(bps),
                "gross_sharpe": g_sharpe,
                "net_sharpe": n_sharpe,
                "ann_turnover": ann_to,
                "ann_cost_drag": float(np.nanmean(drag) * 252.0),
                "net_mdd": max_drawdown(net_ret),
            }
        )


    breakeven = float("nan")
    for (b0, s0), (b1, s1) in zip(pts[:-1], pts[1:]):
        if np.isfinite(s0) and np.isfinite(s1) and s0 >= 0.0 and s1 < 0.0 and (s0 - s1) > 1e-12:
            breakeven = b0 + (s0 / (s0 - s1)) * (b1 - b0)
            break
    if np.isnan(breakeven) and pts and pts[-1][1] >= 0.0:
        breakeven = float("inf")
    return rows, breakeven


def _save_run_artifacts(
    preds_df: pd.DataFrame,
    daily_df: pd.DataFrame,
    ic_df: pd.DataFrame,
    weights_df: pd.DataFrame,
    run_id: str,
    artifacts_dir: Path,
) -> dict[str, Any]:
    """Persist row-level OOS data to results/phase4/artifacts/ and return summary dict."""
    ret_col, to_col = extract_return_and_turnover_cols(daily_df)
    d = daily_df.copy()
    if "date" not in d.columns:
        d = d.reset_index().rename(columns={d.index.name or "index": "date"})
    d["date"] = pd.to_datetime(d["date"])
    merged_daily = d.merge(ic_df, on="date", how="left").sort_values("date").reset_index(drop=True)
    merged_daily["gross_ret_std"] = merged_daily[ret_col].astype(float)
    merged_daily["turnover_std"] = merged_daily[to_col].astype(float)

    preds_df.to_csv(artifacts_dir / f"{run_id}_preds.csv", index=False)
    merged_daily.to_csv(artifacts_dir / f"{run_id}_daily.csv", index=False)
    if not weights_df.empty:
        weights_df.to_csv(artifacts_dir / f"{run_id}_weights.csv", index=False)

    return {
        "n_days": int(len(merged_daily)),
        "n_ic_days": int(merged_daily["daily_rank_ic"].notna().sum()),
        "n_const_days": int(merged_daily["is_constant_pred"].sum()),
        "rank_ic_active_only": float(merged_daily["daily_rank_ic"].dropna().mean()),
        "rank_ic_aligned": float(merged_daily["daily_rank_ic"].fillna(0.0).mean()),
        "gross_sharpe": ann_sharpe(merged_daily["gross_ret_std"]),
        "ann_turnover": float(merged_daily["turnover_std"].mean() * 252.0),
        "gross_mdd": max_drawdown(merged_daily["gross_ret_std"]),
    }


def run_phase4_sweeps(
    config_path: str = "configs/experiment.yaml",
    quick: bool = False,
    skip_window_sweep: bool = False,
) -> None:
    cfg = load_config(config_path)
    p4 = cfg["phase4"]
    results_dir = Path("results")
    artifacts_dir = results_dir / "phase4" / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    prices = fetch_market_data(cfg)
    feature_sets = ["core_9", "high_dim_51"]
    prior_modes = list(p4["prior_modes"])
    shuffle_seeds = list(p4["shuffle_seeds"])[:2] if quick else list(p4["shuffle_seeds"])
    bps_grid = list(p4["cost_bps_grid"])
    cost_scale = float(p4.get("turnover_cost_scale", 1.0))
    use_vol_overlay = bool(p4.get("primary_vol_overlay", False))

    train_win = int(cfg.get("default_train_window", cfg.get("train_window_days")))
    test_win = int(cfg["test_window_days"])
    purge_days = int(cfg["horizon_days"])
    embargo_days = int(cfg["embargo_days"])

    ablation_rows: list[dict[str, Any]] = []
    cost_rows: list[dict[str, Any]] = []
    all_weights: list[pd.DataFrame] = []

    for fs in feature_sets:
        print(f"\n=== Phase 4 Feature Set: {fs} ===")
        panel, feature_cols = build_feature_panel(prices, cfg, fs)
        raw_prior = load_cached_prior(fs)

        
        for base_model in ("ridge", "elasticnet", "lgbm"):
            run_id = f"{fs}__baseline_{base_model}__w{train_win}"
            print(f"  -> Running {run_id}")
            preds_df, _ = run_walk_forward(
                panel,
                feature_cols,
                base_model,
                train_win,
                test_win,
                purge_days,
                embargo_days,
            )
            preds_df["feature_set"] = fs
            preds_df["prior_mode"] = f"baseline_{base_model}"
            preds_df["seed"] = -1
            _, daily_df = evaluate_predictions(preds_df, prices, cfg, use_vol_overlay=use_vol_overlay)
            ic_df = compute_daily_ic(preds_df)
            stats = _save_run_artifacts(preds_df, daily_df, ic_df, pd.DataFrame(), run_id, artifacts_dir)
            saved_daily = pd.read_csv(artifacts_dir / f"{run_id}_daily.csv")
            c_rows, be_bps = compute_cost_curve_for_series(
                saved_daily["gross_ret_std"],
                saved_daily["turnover_std"],
                bps_grid,
                {"run_id": run_id, "feature_set": fs, "prior_mode": f"baseline_{base_model}", "seed": -1},
                turnover_cost_scale=cost_scale,
            )
            cost_rows.extend(c_rows)
            net_map = {int(r["bps"]): r["net_sharpe"] for r in c_rows if r["bps"] in (2.0, 5.0)}
            ablation_rows.append(
                {
                    "run_id": run_id,
                    "feature_set": fs,
                    "prior_mode": f"baseline_{base_model}",
                    "seed": -1,
                    "net_sharpe_2bps": net_map.get(2, float("nan")),
                    "net_sharpe_5bps": net_map.get(5, float("nan")),
                    "breakeven_bps": be_bps,
                    **stats,
                }
            )

       
        for mode in prior_modes:
            seeds = shuffle_seeds if mode == "shuffled" else [None]
            for seed in seeds:
                seed_tag = f"s{seed}" if seed is not None else "sNA"
                run_id = f"{fs}__statsformer_{mode}__{seed_tag}__w{train_win}"
                print(f"  -> Running {run_id}")
                pert_prior = corrupt_prior(raw_prior, mode=mode, seed=seed)
                preds_df, w_recs = run_statsformer_prior_wf(
                    panel=panel,
                    feature_cols=feature_cols,
                    prior_scores=pert_prior,
                    cfg=cfg,
                    feature_set=fs,
                    prior_mode=mode,
                    seed=seed,
                    train_window_days=train_win,
                    test_window_days=test_win,
                    purge_days=purge_days,
                    embargo_days=embargo_days,
                )
                _, daily_df = evaluate_predictions(preds_df, prices, cfg, use_vol_overlay=use_vol_overlay)
                ic_df = compute_daily_ic(preds_df)
                w_df = pd.DataFrame(w_recs)
                if not w_df.empty:
                    all_weights.append(w_df)
                stats = _save_run_artifacts(preds_df, daily_df, ic_df, w_df, run_id, artifacts_dir)
                saved_daily = pd.read_csv(artifacts_dir / f"{run_id}_daily.csv")
                c_rows, be_bps = compute_cost_curve_for_series(
                    saved_daily["gross_ret_std"],
                    saved_daily["turnover_std"],
                    bps_grid,
                    {"run_id": run_id, "feature_set": fs, "prior_mode": mode, "seed": -1 if seed is None else seed},
                    turnover_cost_scale=cost_scale,
                )
                cost_rows.extend(c_rows)
                net_map = {int(r["bps"]): r["net_sharpe"] for r in c_rows if r["bps"] in (2.0, 5.0)}
                ablation_rows.append(
                    {
                        "run_id": run_id,
                        "feature_set": fs,
                        "prior_mode": mode,
                        "seed": -1 if seed is None else seed,
                        "net_sharpe_2bps": net_map.get(2, float("nan")),
                        "net_sharpe_5bps": net_map.get(5, float("nan")),
                        "breakeven_bps": be_bps,
                        **stats,
                    }
                )

    ablation_df = pd.DataFrame(ablation_rows)
    ablation_df.to_csv(results_dir / "phase4_ablation_raw.csv", index=False)

    
    num_cols = [
        "rank_ic_active_only",
        "rank_ic_aligned",
        "gross_sharpe",
        "net_sharpe_2bps",
        "net_sharpe_5bps",
        "ann_turnover",
        "gross_mdd",
        "breakeven_bps",
        "n_ic_days",
        "n_const_days",
    ]
    summary_df = ablation_df.groupby(["feature_set", "prior_mode"], as_index=False)[num_cols].agg(["mean", "std"])
    summary_df.columns = [f"{a}_{b}" if b else a for a, b in summary_df.columns]
    summary_df.to_csv(results_dir / "phase4_ablation_summary.csv", index=False)

    pd.DataFrame(cost_rows).to_csv(results_dir / "phase4_cost_sweep.csv", index=False)
    if all_weights:
        pd.concat(all_weights, ignore_index=True).to_csv(results_dir / "phase4_all_weights.csv", index=False)

    
    if not skip_window_sweep:
        win_rows: list[dict[str, Any]] = []
        win_grid = [126, 252, 504] if quick else list(p4.get("window_sweep_days", [63, 126, 252, 504]))
        pinned_oos_start = "2020-05-19"
        for fs in feature_sets:
            panel, feature_cols = build_feature_panel(prices, cfg, fs)
            raw_prior = load_cached_prior(fs)
            for w_days in win_grid:
                for mode in ("real", "uniform"):
                    print(f"  -> Window sweep: {fs} | w={w_days} | {mode}")
                    pert = corrupt_prior(raw_prior, mode=mode)
                    preds_df, _ = run_statsformer_prior_wf(
                        panel=panel,
                        feature_cols=feature_cols,
                        prior_scores=pert,
                        cfg=cfg,
                        feature_set=fs,
                        prior_mode=mode,
                        seed=None,
                        train_window_days=int(w_days),
                        test_window_days=test_win,
                        purge_days=purge_days,
                        embargo_days=embargo_days,
                        min_test_date=pinned_oos_start,
                    )
                    preds_df = preds_df[pd.to_datetime(preds_df["date"]) >= pd.to_datetime(pinned_oos_start)].copy()
                    if preds_df.empty:
                        continue
                    _, daily_df = evaluate_predictions(preds_df, prices, cfg, use_vol_overlay=use_vol_overlay)
                    ret_col, to_col = extract_return_and_turnover_cols(daily_df)
                    ic_df = compute_daily_ic(preds_df)
                    g_ret = daily_df[ret_col].astype(float)
                    to = daily_df[to_col].astype(float)
                    net5 = g_ret - cost_scale * to * (5.0 / 10000.0)
                    win_rows.append(
                        {
                            "feature_set": fs,
                            "train_window": int(w_days),
                            "prior_mode": mode,
                            "n_days": int(len(daily_df)),
                            "rank_ic_active_only": float(ic_df["daily_rank_ic"].dropna().mean()),
                            "rank_ic_aligned": float(ic_df["daily_rank_ic"].fillna(0.0).mean()),
                            "gross_sharpe": ann_sharpe(g_ret),
                            "net_sharpe_5bps": ann_sharpe(net5),
                            "ann_turnover": float(to.mean() * 252.0),
                        }
                    )
        pd.DataFrame(win_rows).to_csv(results_dir / "phase4_window_sweep.csv", index=False)

    print("\n[OK] Phase 4 sweeps finished.")