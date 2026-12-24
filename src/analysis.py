"""Phase 4 statistical inference, macro-shock slicing, and weight diagnostics."""

from __future__ import annotations

import re
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from src.data_loader import load_config
from src.sweeps import ann_sharpe, max_drawdown


def newey_west_mean_test(
    series: np.ndarray | pd.Series,
    maxlags: int = 5,
    use_correction: bool = True,
) -> dict[str, float]:
    """Two-sided Bartlett Newey-West (HAC) t-test for H0: mean(series) == 0."""
    x = np.asarray(series, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 3:
        return {"n": float(n), "mean": float("nan"), "nw_se": float("nan"), "t_stat": float("nan"), "p_val": float("nan")}

    mu = float(np.mean(x))
    e = x - mu
    gamma0 = float(np.dot(e, e) / n)
    lrv = gamma0
    for k in range(1, min(int(maxlags), n - 1) + 1):
        w = 1.0 - k / (float(maxlags) + 1.0)
        gammak = float(np.dot(e[k:], e[:-k]) / n)
        lrv += 2.0 * w * gammak

    if use_correction:
        lrv *= n / (n - 1.0)
    lrv = max(lrv, 0.0)
    se = float(np.sqrt(lrv / n))
    if se < 1e-18:
        return {"n": float(n), "mean": mu, "nw_se": se, "t_stat": 0.0, "p_val": 1.0}

    t_stat = mu / se
    p_val = float(2.0 * stats.t.sf(abs(t_stat), df=n - 1))
    return {"n": float(n), "mean": mu, "nw_se": se, "t_stat": float(t_stat), "p_val": p_val}


def dm_hln_test(
    loss_diff: np.ndarray | pd.Series,
    horizon: int = 5,
    maxlags: int | None = None,
) -> dict[str, float]:
    """Diebold-Mariano test with Harvey-Leybourne-Newbold (HLN) finite-sample correction.

    loss_diff = loss(model_1) - loss(model_2). Negative mean => model_1 has lower error.
    """
    d = np.asarray(loss_diff, dtype=float)
    d = d[np.isfinite(d)]
    n = len(d)
    lags = (horizon - 1) if maxlags is None else int(maxlags)
    if n <= 2 * horizon:
        return {"dm_hln": float("nan"), "p_val": float("nan"), "mean_loss_diff": float("nan")}

    nw = newey_west_mean_test(d, maxlags=lags, use_correction=False)
    dm = nw["t_stat"]
    if not np.isfinite(dm):
        return {"dm_hln": float("nan"), "p_val": float("nan"), "mean_loss_diff": nw["mean"]}

    h = float(horizon)
    adj = np.sqrt(max(n + 1.0 - 2.0 * h + (h * (h - 1.0)) / n, 1e-12) / n)
    dm_hln = float(dm * adj)
    p_val = float(2.0 * stats.t.sf(abs(dm_hln), df=n - 1))
    return {"dm_hln": dm_hln, "p_val": p_val, "mean_loss_diff": nw["mean"]}


def circular_block_bootstrap_diff(
    r1: np.ndarray,
    r2: np.ndarray,
    ic1: np.ndarray,
    ic2: np.ndarray,
    block_len: int = 10,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Circular moving-block bootstrap over dates (cross-section preserved per date)."""
    n = len(r1)
    if n < block_len + 2:
        return {
            "sharpe_diff_lo95": float("nan"),
            "sharpe_diff_hi95": float("nan"),
            "ic_diff_lo95": float("nan"),
            "ic_diff_hi95": float("nan"),
        }
    rng = np.random.default_rng(int(seed))
    n_blocks = int(np.ceil(n / block_len))
    offsets = np.arange(block_len)

    s_diffs = np.empty(n_boot, dtype=float)
    ic_diffs = np.empty(n_boot, dtype=float)
    d_ic = ic1 - ic2

    for b in range(n_boot):
        starts = rng.integers(0, n, size=n_blocks)
        idx = ((starts[:, None] + offsets[None, :]) % n).ravel()[:n]
        s_diffs[b] = ann_sharpe(r1[idx]) - ann_sharpe(r2[idx])
        ic_diffs[b] = float(np.nanmean(d_ic[idx]))

    return {
        "sharpe_diff_lo95": float(np.nanpercentile(s_diffs, 2.5)),
        "sharpe_diff_hi95": float(np.nanpercentile(s_diffs, 97.5)),
        "ic_diff_lo95": float(np.nanpercentile(ic_diffs, 2.5)),
        "ic_diff_hi95": float(np.nanpercentile(ic_diffs, 97.5)),
    }


def adjust_fdr(pvals: list[float], method: str = "by") -> list[float]:
    """FDR adjustment using scipy.stats.false_discovery_control (BY for correlated tests)."""
    arr = np.asarray(pvals, dtype=float)
    valid = np.isfinite(arr)
    out = np.full_like(arr, np.nan)
    if not np.any(valid):
        return out.tolist()
    if hasattr(stats, "false_discovery_control"):
        out[valid] = stats.false_discovery_control(np.clip(arr[valid], 0.0, 1.0), method=method)
    else:
        # Fallback Benjamini-Hochberg / Yekutieli implementation
        pv = np.clip(arr[valid], 0.0, 1.0)
        m = len(pv)
        order = np.argsort(pv)
        ranked = pv[order]
        c_m = float(np.sum(1.0 / np.arange(1, m + 1))) if method == "by" else 1.0
        adj = ranked * (m * c_m) / np.arange(1, m + 1)
        adj = np.minimum.accumulate(adj[::-1])[::-1]
        res = np.empty(m, dtype=float)
        res[order] = np.clip(adj, 0.0, 1.0)
        out[valid] = res
    return out.tolist()


def _load_avg_shuffled_series(fs: str, artifacts_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Average daily returns/IC and ticker-level predictions across all shuffled seeds."""
    daily_files = sorted(artifacts_dir.glob(f"{fs}__statsformer_shuffled__s*_daily.csv"))
    pred_files = sorted(artifacts_dir.glob(f"{fs}__statsformer_shuffled__s*_preds.csv"))
    if not daily_files or not pred_files:
        raise FileNotFoundError(f"Missing shuffled artifacts for {fs} in {artifacts_dir}")

    d_all = pd.concat([pd.read_csv(f) for f in daily_files], ignore_index=True)
    d_all["date"] = pd.to_datetime(d_all["date"])
    d_all["ic_aligned"] = d_all["daily_rank_ic"].fillna(0.0)
    d_avg = (
        d_all.groupby("date", as_index=False)[["gross_ret_std", "turnover_std", "ic_aligned"]]
        .mean()
        .sort_values("date")
    )

    p_all = pd.concat([pd.read_csv(f)[["date", "ticker", "y_true", "y_pred"]] for f in pred_files], ignore_index=True)
    p_all["date"] = pd.to_datetime(p_all["date"])
    p_avg = p_all.groupby(["date", "ticker"], as_index=False).agg(y_true=("y_true", "first"), y_pred=("y_pred", "mean"))
    return d_avg, p_avg


def _load_run_pair(run_id: str, artifacts_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    d = pd.read_csv(artifacts_dir / f"{run_id}_daily.csv")
    d["date"] = pd.to_datetime(d["date"])
    d["ic_aligned"] = d["daily_rank_ic"].fillna(0.0)
    p = pd.read_csv(artifacts_dir / f"{run_id}_preds.csv")[["date", "ticker", "y_true", "y_pred"]]
    p["date"] = pd.to_datetime(p["date"])
    return d.sort_values("date"), p


def _pair_inference(
    label: str,
    tier: str,
    fs: str,
    d1: pd.DataFrame,
    p1: pd.DataFrame,
    d2: pd.DataFrame,
    p2: pd.DataFrame,
    horizon: int,
    cost_bps: float,
    cost_scale: float,
    maxlags: int,
    maxlags_sens: int,
    block_len: int,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    dm = d1[["date", "gross_ret_std", "turnover_std", "ic_aligned"]].merge(
        d2[["date", "gross_ret_std", "turnover_std", "ic_aligned"]],
        on="date",
        how="inner",
        suffixes=("_1", "_2"),
    )
    r1 = (dm["gross_ret_std_1"] - cost_scale * dm["turnover_std_1"] * (cost_bps / 10000.0)).to_numpy(dtype=float)
    r2 = (dm["gross_ret_std_2"] - cost_scale * dm["turnover_std_2"] * (cost_bps / 10000.0)).to_numpy(dtype=float)
    ic1 = dm["ic_aligned_1"].to_numpy(dtype=float)
    ic2 = dm["ic_aligned_2"].to_numpy(dtype=float)

    nw_ret = newey_west_mean_test(r1 - r2, maxlags=maxlags)
    nw_ret_s = newey_west_mean_test(r1 - r2, maxlags=maxlags_sens)
    nw_ic = newey_west_mean_test(ic1 - ic2, maxlags=maxlags)

    pm = p1.merge(p2, on=["date", "ticker", "y_true"], how="inner", suffixes=("_1", "_2"))
    pm["d_mse"] = (pm["y_true"] - pm["y_pred_1"]) ** 2 - (pm["y_true"] - pm["y_pred_2"]) ** 2
    pm["d_mae"] = (pm["y_true"] - pm["y_pred_1"]).abs() - (pm["y_true"] - pm["y_pred_2"]).abs()
    daily_loss = pm.groupby("date", as_index=True)[["d_mse", "d_mae"]].mean().sort_index()

    dm_mse = dm_hln_test(daily_loss["d_mse"], horizon=horizon, maxlags=horizon - 1)
    dm_mae = dm_hln_test(daily_loss["d_mae"], horizon=horizon, maxlags=horizon - 1)
    boot = circular_block_bootstrap_diff(r1, r2, ic1, ic2, block_len=block_len, n_boot=n_boot, seed=seed)

    return {
        "feature_set": fs,
        "comparison": label,
        "tier": tier,
        "n_days": int(len(dm)),
        "net_sharpe_1_5bps": ann_sharpe(r1),
        "net_sharpe_2_5bps": ann_sharpe(r2),
        "sharpe_diff_5bps": ann_sharpe(r1) - ann_sharpe(r2),
        "nw_ret_diff_t": nw_ret["t_stat"],
        "nw_ret_diff_p": nw_ret["p_val"],
        "nw_ret_diff_p_lag10": nw_ret_s["p_val"],
        "ic_diff_aligned": float(np.mean(ic1 - ic2)),
        "nw_ic_diff_t": nw_ic["t_stat"],
        "nw_ic_diff_p": nw_ic["p_val"],
        "dm_mse_hln": dm_mse["dm_hln"],
        "dm_mse_p": dm_mse["p_val"],
        "dm_mae_hln": dm_mae["dm_hln"],
        "dm_mae_p": dm_mae["p_val"],
        **boot,
    }


def slice_regimes(
    artifacts_dir: Path,
    event_windows: dict[str, list[str]],
    train_win: int,
    cost_scale: float,
    descriptive_max_days: int = 120,
) -> pd.DataFrame:
    """Slice saved daily series across all 6 shock windows plus pooled shock vs non-shock."""
    rows: list[dict[str, Any]] = []
    for fs in ("core_9", "high_dim_51"):
        run_ids = [
            (f"{fs}__statsformer_real__sNA__w{train_win}", "statsformer_real"),
            (f"{fs}__statsformer_uniform__sNA__w{train_win}", "statsformer_uniform"),
            (f"{fs}__statsformer_inverted__sNA__w{train_win}", "statsformer_inverted"),
            (f"{fs}__baseline_ridge__w{train_win}", "baseline_ridge"),
            (f"{fs}__baseline_elasticnet__w{train_win}", "baseline_elasticnet"),
            (f"{fs}__baseline_lgbm__w{train_win}", "baseline_lgbm"),
        ]
        for run_id, label in run_ids:
            d = pd.read_csv(artifacts_dir / f"{run_id}_daily.csv")
            d["date"] = pd.to_datetime(d["date"])
            d["ic_aligned"] = d["daily_rank_ic"].fillna(0.0)
            d["net_ret_5"] = d["gross_ret_std"] - cost_scale * d["turnover_std"] * (5.0 / 10000.0)

            any_shock = np.zeros(len(d), dtype=bool)
            for w_name, (start_s, end_s) in event_windows.items():
                ws, we = pd.to_datetime(start_s), pd.to_datetime(end_s)
                mask = (d["date"] >= ws) & (d["date"] <= we)
                any_shock |= mask.to_numpy(dtype=bool)
                sub = d.loc[mask]
                n_days = int(len(sub))
                if n_days == 0:
                    continue
                is_partial = bool(sub["date"].min() > ws + pd.Timedelta(days=5))
                rows.append(
                    {
                        "feature_set": fs,
                        "model": label,
                        "window": w_name,
                        "oos_start": sub["date"].min().strftime("%Y-%m-%d"),
                        "oos_end": sub["date"].max().strftime("%Y-%m-%d"),
                        "n_days": n_days,
                        "approx_5d_blocks": round(n_days / 5.0, 1),
                        "is_partial_oos": is_partial,
                        "descriptive_only": bool(n_days < descriptive_max_days),
                        "rank_ic_aligned": float(sub["ic_aligned"].mean()),
                        "gross_sharpe": ann_sharpe(sub["gross_ret_std"]),
                        "net_sharpe_5bps": ann_sharpe(sub["net_ret_5"]),
                        "gross_mdd": max_drawdown(sub["gross_ret_std"]),
                    }
                )

            for pooled_name, mask in (("all_shocks_pooled", any_shock), ("non_shock_pooled", ~any_shock)):
                sub = d.loc[mask]
                n_days = int(len(sub))
                if n_days == 0:
                    continue
                rows.append(
                    {
                        "feature_set": fs,
                        "model": label,
                        "window": pooled_name,
                        "oos_start": sub["date"].min().strftime("%Y-%m-%d"),
                        "oos_end": sub["date"].max().strftime("%Y-%m-%d"),
                        "n_days": n_days,
                        "approx_5d_blocks": round(n_days / 5.0, 1),
                        "is_partial_oos": False,
                        "descriptive_only": bool(n_days < descriptive_max_days),
                        "rank_ic_aligned": float(sub["ic_aligned"].mean()),
                        "gross_sharpe": ann_sharpe(sub["gross_ret_std"]),
                        "net_sharpe_5bps": ann_sharpe(sub["net_ret_5"]),
                        "gross_mdd": max_drawdown(sub["gross_ret_std"]),
                    }
                )
    return pd.DataFrame(rows)


def analyze_weights(weights_path: Path, event_windows: dict[str, list[str]]) -> pd.DataFrame:
    """Compute effective temperature, Lasso/Ridge split, and 0.125 fallback rate per regime."""
    w = pd.read_csv(weights_path)
    w["test_start_dt"] = pd.to_datetime(w["test_start"])
    w_cols = [c for c in w.columns if "__t" in c]
    if not w_cols:
        return pd.DataFrame()

    temps: dict[str, float] = {}
    for c in w_cols:
        m = re.search(r"__t([0-9.]+)", c)
        temps[c] = float(m.group(1)) if m else 0.0

    lasso_cols = [c for c in w_cols if "lasso" in c.lower()]
    ridge_cols = [c for c in w_cols if "ridge" in c.lower()]
    gt0_cols = [c for c in w_cols if temps[c] > 0.0]

    w["eff_temp"] = sum(w[c] * temps[c] for c in w_cols)
    w["lasso_share"] = w[lasso_cols].sum(axis=1) if lasso_cols else np.nan
    w["ridge_share"] = w[ridge_cols].sum(axis=1) if ridge_cols else np.nan
    w["prior_weight_gt0"] = w[gt0_cols].sum(axis=1) if gt0_cols else np.nan
    w["is_uniform_fallback"] = (w[w_cols].sub(1.0 / len(w_cols)).abs().max(axis=1) < 1e-12)

    def _tag_shock(dt: pd.Timestamp) -> str:
        for name, (s, e) in event_windows.items():
            if pd.to_datetime(s) <= dt <= pd.to_datetime(e):
                return name
        return "non_shock"

    w["regime_at_fold_start"] = w["test_start_dt"].map(_tag_shock)
    return (
        w.groupby(["feature_set", "prior_mode"], as_index=False)
        .agg(
            n_folds=("fold", "count"),
            uniform_fallback_rate=("is_uniform_fallback", "mean"),
            eff_temp_mean=("eff_temp", "mean"),
            lasso_share_mean=("lasso_share", "mean"),
            ridge_share_mean=("ridge_share", "mean"),
            prior_weight_gt0_mean=("prior_weight_gt0", "mean"),
        )
    )


def run_phase4_analysis(config_path: str = "configs/experiment.yaml", quick: bool = False) -> None:
    cfg = load_config(config_path)
    p4 = cfg["phase4"]
    results_dir = Path("results")
    artifacts_dir = results_dir / "phase4" / "artifacts"

    train_win = int(cfg.get("default_train_window", cfg.get("train_window_days")))
    horizon = int(cfg["horizon_days"])
    cost_scale = float(p4.get("turnover_cost_scale", 1.0))
    maxlags = int(p4.get("nw_maxlags", 5))
    maxlags_sens = int(p4.get("nw_sensitivity_maxlags", 10))
    block_len = int(p4.get("bootstrap_block_len", 10))
    n_boot = 400 if quick else int(p4.get("bootstrap_draws", 2000))
    seed = int(p4.get("bootstrap_seed", 42))
    event_windows = dict(p4["event_windows"])

    inf_rows: list[dict[str, Any]] = []
    for fs in ("core_9", "high_dim_51"):
        d_real, p_real = _load_run_pair(f"{fs}__statsformer_real__sNA__w{train_win}", artifacts_dir)
        d_uni, p_uni = _load_run_pair(f"{fs}__statsformer_uniform__sNA__w{train_win}", artifacts_dir)
        d_inv, p_inv = _load_run_pair(f"{fs}__statsformer_inverted__sNA__w{train_win}", artifacts_dir)
        d_shuf, p_shuf = _load_avg_shuffled_series(fs, artifacts_dir)
        d_ridge, p_ridge = _load_run_pair(f"{fs}__baseline_ridge__w{train_win}", artifacts_dir)
        d_en, p_en = _load_run_pair(f"{fs}__baseline_elasticnet__w{train_win}", artifacts_dir)
        d_lgb, p_lgb = _load_run_pair(f"{fs}__baseline_lgbm__w{train_win}", artifacts_dir)

        pairs = [
            ("real_vs_uniform", "primary", d_real, p_real, d_uni, p_uni),
            ("real_vs_shuffled_mean", "primary", d_real, p_real, d_shuf, p_shuf),
            ("real_vs_inverted", "secondary", d_real, p_real, d_inv, p_inv),
            ("real_vs_ridge", "primary", d_real, p_real, d_ridge, p_ridge),
            ("real_vs_elasticnet", "secondary", d_real, p_real, d_en, p_en),
            ("real_vs_lgbm", "secondary", d_real, p_real, d_lgb, p_lgb),
        ]
        for label, tier, d1, p1, d2, p2 in pairs:
            inf_rows.append(
                _pair_inference(
                    label=label,
                    tier=tier,
                    fs=fs,
                    d1=d1,
                    p1=p1,
                    d2=d2,
                    p2=p2,
                    horizon=horizon,
                    cost_bps=5.0,
                    cost_scale=cost_scale,
                    maxlags=maxlags,
                    maxlags_sens=maxlags_sens,
                    block_len=block_len,
                    n_boot=n_boot,
                    seed=seed,
                )
            )

    inf_df = pd.DataFrame(inf_rows)
    sec_mask = inf_df["tier"] == "secondary"
    for p_col in ("nw_ret_diff_p", "nw_ic_diff_p", "dm_mse_p"):
        inf_df[f"{p_col}_fdr_by"] = np.nan
        inf_df.loc[sec_mask, f"{p_col}_fdr_by"] = adjust_fdr(
            inf_df.loc[sec_mask, p_col].tolist(), method="by"
        )
    inf_df.to_csv(results_dir / "phase4_inference.csv", index=False)

    regime_df = slice_regimes(
        artifacts_dir=artifacts_dir,
        event_windows=event_windows,
        train_win=train_win,
        cost_scale=cost_scale,
        descriptive_max_days=int(p4.get("descriptive_max_days", 120)),
    )
    regime_df.to_csv(results_dir / "phase4_regime_slices.csv", index=False)

    w_path = results_dir / "phase4_all_weights.csv"
    if w_path.exists():
        w_diag = analyze_weights(w_path, event_windows)
        if w_diag.empty:
            warnings.warn(f"{w_path} has no '__t' weight columns; skipping phase4_weight_diagnostics.csv. "
                          "Use experiments/phase41 for saved stacking weights.", RuntimeWarning, stacklevel=2)
        else:
            w_diag.to_csv(results_dir / "phase4_weight_diagnostics.csv", index=False)

    print("[OK] Phase 4 inference, regime slices, and weight diagnostics written.")