import numpy as np
import pandas as pd


def compute_ic_stats(preds_df: pd.DataFrame) -> dict:
    """Compute cross-sectional daily Pearson IC and Spearman Rank IC."""
    pearson_vals = []
    spearman_vals = []
    for _, g in preds_df.groupby("date"):
        if g["y_pred"].nunique() < 2 or g["y_true"].nunique() < 2:
            continue
        pearson_vals.append(g["y_pred"].corr(g["y_true"], method="pearson"))
        spearman_vals.append(g["y_pred"].corr(g["y_true"], method="spearman"))

    ic_s = pd.Series(pearson_vals, dtype=float).dropna()
    ric_s = pd.Series(spearman_vals, dtype=float).dropna()
    return {
        "ic_mean": float(ic_s.mean()) if len(ic_s) else np.nan,
        "rank_ic_mean": float(ric_s.mean()) if len(ric_s) else np.nan,
        "rank_ic_pos_pct": float((ric_s > 0).mean()) if len(ric_s) else np.nan,
        "n_ic_days": int(len(ric_s)),
    }


def evaluate_predictions(
    preds_df: pd.DataFrame,
    prices: pd.DataFrame,
    cfg: dict,
    use_vol_overlay: bool = False,
    tickers: list[str] | None = None,
) -> tuple[dict, pd.DataFrame]:
    """
    Evaluate long-short dollar-neutral portfolio from OOS panel predictions.
    Returns (summary_metrics_dict, daily_series_df).
    """
    universe = tickers if tickers is not None else cfg["universe"]
    rf_col = cfg["risk_free_ticker"]
    horizon = cfg["horizon_days"]
    tx_costs = cfg["tx_cost_bps"]

    vol_cfg = cfg.get("vol_overlay", {})
    lookback = vol_cfg.get("lookback_days", 10)
    target_vol = vol_cfg.get("target_vol_annual", 0.10)
    max_lev = vol_cfg.get("max_leverage", 2.0)

    df = preds_df[preds_df["ticker"].isin(universe)].copy()
    ic_stats = compute_ic_stats(df)

    # Target dollar-neutral weights
    preds_wide = df.pivot(index="date", columns="ticker", values="y_pred").sort_index()
    centered = preds_wide.sub(preds_wide.mean(axis=1), axis=0)
    gross = centered.abs().sum(axis=1).replace(0.0, np.nan)
    w_target = centered.div(gross, axis=0).fillna(0.0)

    # Overlapping h-day tranche smoothing 
    w_held = w_target.rolling(horizon, min_periods=1).mean()

    # Realized 1-day excess returns aligned to realization date d
    rf_1d = (prices[rf_col] / 100.0) / 252.0
    asset_r1d = prices[universe].pct_change().sub(rf_1d, axis=0)

    common_idx = w_held.index.intersection(asset_r1d.index)
    w_h = w_held.reindex(common_idx)
    r1d = asset_r1d.reindex(common_idx).fillna(0.0)

    # Weights decided at close of d-1 earn the 1-day return realized on day d
    port_raw_realized = (w_h.shift(1) * r1d).sum(axis=1)

    # 4. Strictly lagged daily volatility-scaling overlay
    if use_vol_overlay:
        realized_vol = (
            port_raw_realized.rolling(lookback, min_periods=lookback).std()
            * np.sqrt(252)
        )
        # Shift by 1 so the scaler at decision date t only sees vol through t-1
        scaler = (target_vol / (realized_vol.shift(1) + 1e-8)).clip(0.0, max_lev)
        scaler = scaler.fillna(1.0)
        w_final = w_h.mul(scaler, axis=0)
    else:
        w_final = w_h

    gross_ret = (w_final.shift(1) * r1d).sum(axis=1).iloc[1:]
    turnover = w_final.diff().abs().sum(axis=1).shift(1).iloc[1:].fillna(0.0)

    def _stats(ret_series: pd.Series) -> tuple[float, float, float, float]:
        ann_ret = float(ret_series.mean() * 252)
        ann_vol = float(ret_series.std() * np.sqrt(252))
        sharpe = ann_ret / (ann_vol + 1e-12)
        eq = (1.0 + ret_series).cumprod()
        mdd = float((eq / eq.cummax() - 1.0).min())
        return sharpe, ann_ret, ann_vol, mdd

    g_sharpe, g_ret, g_vol, g_mdd = _stats(gross_ret)
    metrics = {
        **ic_stats,
        "use_vol_overlay": use_vol_overlay,
        "ann_turnover": float(turnover.mean() * 252),
        "gross_sharpe": g_sharpe,
        "gross_ann_ret": g_ret,
        "gross_ann_vol": g_vol,
        "gross_mdd": g_mdd,
    }

    daily = pd.DataFrame(
        {"gross_ret": gross_ret, "turnover": turnover},
        index=gross_ret.index,
    )

    # Transaction cost sweep AFTER vol scaling
    for bps in tx_costs:
        net_ret = gross_ret - turnover * (bps / 10_000.0)
        n_sharpe, _, _, n_mdd = _stats(net_ret)
        metrics[f"net_sharpe_{bps}bps"] = n_sharpe
        metrics[f"net_mdd_{bps}bps"] = n_mdd
        daily[f"net_ret_{bps}bps"] = net_ret

    return metrics, daily