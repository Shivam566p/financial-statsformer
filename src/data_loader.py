from pathlib import Path
import pandas as pd
import yaml


def load_config(path: str = "configs/experiment.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def fetch_market_data(cfg: dict, cache_path: str = "data/prices.parquet") -> pd.DataFrame:
    tickers = cfg["universe"] + [cfg["risk_free_ticker"]]
    cache = Path(cache_path)
    if cache.exists():
        cached = pd.read_parquet(cache)
        if not cached.empty and set(tickers).issubset(cached.columns):
            return cached

    # lazy import so tests don't need yfinance
    import yfinance as yf

    raw = yf.download(
        tickers,
        start=cfg["start_date"],
        end=cfg["end_date"],
        auto_adjust=True,
        progress=False,
        threads=False,  # prevents concurrent SQLite lock on Windows
    )["Close"]

    if isinstance(raw, pd.Series):
        raw = raw.to_frame(name=tickers[0])

    missing = [t for t in tickers if t not in raw.columns or raw[t].isna().all()]
    if missing:
        raise RuntimeError(f"Failed to download tickers: {missing}")

    # Forward-fill occasional holiday mismatches, drop leading NaNs
    raw = raw.sort_index().ffill().dropna()
    if raw.empty:
        raise RuntimeError("Downloaded price table is empty after dropna().")

    cache.parent.mkdir(parents=True, exist_ok=True)
    raw.to_parquet(cache)
    return raw


def build_targets(prices: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Compute forward horizon excess returns in long (date, ticker) format."""
    h = cfg["horizon_days"]
    rf_col = cfg["risk_free_ticker"]
    asset_cols = cfg["universe"]

    
    fwd_ret = prices[asset_cols].pct_change(h).shift(-h)

    # Convert annualized T-bill yield (%) to an h-day risk-free return
    rf_daily = (prices[rf_col] / 100.0) / 252.0
    rf_fwd = rf_daily * h

    excess_ret = fwd_ret.sub(rf_fwd, axis=0)
    targets = excess_ret.stack().rename("target_excess_ret").reset_index()
    targets.columns = ["date", "ticker", "target_excess_ret"]
    return targets.dropna()