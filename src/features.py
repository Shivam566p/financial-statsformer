import numpy as np
import pandas as pd


def build_features(
    prices: pd.DataFrame,
    universe: list[str],
    high_dim: bool = False,
) -> pd.DataFrame:
    """
    Build strictly lagged (.shift(1)) features in long (date, ticker) format.

    high_dim - default False
        False -> 9 core per-ETF features (11 columns total with date, ticker).
        True  -> adds 6 extra per-ETF + 36 macro cross-asset features (51 features / 53 columns total).
    """
    px = prices[universe].copy()
    rets = px.pct_change()
    spy_r = rets["SPY"]

    # Shared macro / cross-asset signals (all shifted by 1 day)
    macro = pd.DataFrame(index=px.index)
    if high_dim:
        anchors = ["SPY", "TLT", "USO", "UUP", "GLD", "HYG"]
        for a in anchors:
            for w in [1, 5, 21, 63]:
                macro[f"mkt_{a.lower()}_ret_{w}d"] = px[a].pct_change(w).shift(1)
            macro[f"mkt_{a.lower()}_vol_21d"] = (
                rets[a].rolling(21).std() * np.sqrt(252)
            ).shift(1)

        # Classic 21-day macro/sector relative-strength spreads
        macro["spread_xle_xlk_21d"] = (
            px["XLE"].pct_change(21) - px["XLK"].pct_change(21)
        ).shift(1)
        macro["spread_hyg_tlt_21d"] = (
            px["HYG"].pct_change(21) - px["TLT"].pct_change(21)
        ).shift(1)
        macro["spread_iwm_spy_21d"] = (
            px["IWM"].pct_change(21) - px["SPY"].pct_change(21)
        ).shift(1)
        macro["spread_gld_uup_21d"] = (
            px["GLD"].pct_change(21) - px["UUP"].pct_change(21)
        ).shift(1)

        # Stock-bond & stock-oil rolling regime correlations
        macro["corr_spy_tlt_63d"] = spy_r.rolling(63).corr(rets["TLT"]).shift(1)
        macro["corr_spy_uso_63d"] = spy_r.rolling(63).corr(rets["USO"]).shift(1)

    frames = []
    for ticker in universe:
        p = px[ticker]
        r = rets[ticker]

        df = pd.DataFrame(index=px.index)
        df["ticker"] = ticker

        # --- Core 9 per-ETF features ---
        for w in [1, 5, 21, 63]:
            df[f"ret_{w}d"] = p.pct_change(w).shift(1)
        for w in [10, 21, 63]:
            df[f"vol_{w}d"] = (r.rolling(w).std() * np.sqrt(252)).shift(1)

        spy_var = spy_r.rolling(63).var().replace(0.0, np.nan)
        df["beta_spy_63d"] = (r.rolling(63).cov(spy_r) / spy_var).shift(1)

        r21 = p.pct_change(21)
        r21_std = r21.rolling(63).std().replace(0.0, np.nan)
        df["mom_z_21d"] = ((r21 - r21.rolling(63).mean()) / r21_std).shift(1)

        # --- Extra features for high_dim (+6 per-ETF, +36 macro = 51 total) ---
        if high_dim:
            vol_63 = r.rolling(63).std().replace(0.0, np.nan)
            df["vol_ratio_10_63"] = (r.rolling(10).std() / vol_63).shift(1)
            df["ret_accel_5_21"] = (p.pct_change(5) - p.pct_change(21) / 4.2).shift(1)
            df["corr_tlt_63d"] = r.rolling(63).corr(rets["TLT"]).shift(1)
            df["corr_uso_63d"] = r.rolling(63).corr(rets["USO"]).shift(1)
            df["corr_uup_63d"] = r.rolling(63).corr(rets["UUP"]).shift(1)
            df["drawdown_63d"] = (p / p.rolling(63).max() - 1.0).shift(1)
            df = pd.concat([df, macro], axis=1)

        df.index.name = "date"
        frames.append(df.reset_index())

    panel = pd.concat(frames, ignore_index=True)
    num_cols = panel.select_dtypes(include=[np.number]).columns
    panel[num_cols] = panel[num_cols].replace([np.inf, -np.inf], np.nan)
    return panel.dropna().reset_index(drop=True)