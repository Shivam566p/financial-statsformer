"""Freeze a protocol and run a separate evaluation on post-freeze data."""

import argparse
from datetime import date, datetime, timezone
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.phase41.data import digest, inputs, panel, prior
from experiments.phase41.models import prepare
from experiments.phase41.portfolio import targets, realized, ic
from .models import coordinates, divisor
from .summarize import comparison

EXCHANGE = "XNYS"
PROTOCOL = dict(learner="ridge", temperature=1., train_days=504, refit_days=63,
                features=["core_9", "high_dim_51"], priors=["real", "uniform"],
                cost_bps=5., row_order="trading dates, then ticker",
                ridge_grid="logspace(7, -1, 17)")


def protocol_files():
    return sorted({Path("configs/experiment.yaml"), Path("src/features.py"), Path("src/priors.py"),
                   Path("pyproject.toml"), Path("requirements-lock.txt"),
                   *Path("experiments/phase41").glob("*.py"), *Path("experiments/phase42").glob("*.py"),
                   *Path("data/priors_cache").glob("*.json"), *Path("data/priors_cache").glob("prompt*.txt")})


def calendar_metadata():
    try:
        release = version("exchange-calendars")
    except PackageNotFoundError as exc:
        raise SystemExit("The forward runner requires exchange-calendars. "
                         "Install phase42/requirements.txt first.") from exc
    return dict(exchange=EXCHANGE, package="exchange-calendars", version=release)


def nyse_sessions(start, end):
    import exchange_calendars

    # Padding gives sessions_in_range bounds even when a limit is a holiday.
    pad = pd.Timedelta(days=7)
    calendar = exchange_calendars.get_calendar(EXCHANGE, start=start-pad, end=end+pad)
    return calendar.sessions_in_range(start, end).tz_localize(None)


def verify_trading_sessions(reference, extension, through=None, sessions=None):
    """Compare the entire appended price calendar against independent NYSE sessions."""
    start = reference[-1] + pd.Timedelta(days=1)
    end = extension[-1] if through is None else pd.Timestamp(through)
    if end < reference[-1]:
        raise ValueError("Calendar cutoff precedes the frozen price history")
    if extension[-1] > end:
        raise ValueError("Price data extend beyond the declared completed-session cutoff")
    actual = extension[len(reference):]
    expected = pd.DatetimeIndex([], dtype="datetime64[ns]")
    if end >= start:
        load_sessions = nyse_sessions if sessions is None else sessions
        expected = pd.DatetimeIndex(load_sessions(start, end))
    if not actual.equals(expected):
        missing, unexpected = expected.difference(actual), actual.difference(expected)
        def fmt(index):
            return ", ".join(index[:5].strftime("%Y-%m-%d")) or "none"

        raise ValueError(f"NYSE trading calendar mismatch. Missing sessions "
                         f"({len(missing)}): {fmt(missing)}. Unexpected dates "
                         f"({len(unexpected)}): {fmt(unexpected)}.")
    return expected


def freeze(reference, manifest):
    _, prices = inputs(reference)
    now = datetime.now(timezone.utc)
    record = dict(frozen_at_utc=now.isoformat(), evaluation_after=now.date().isoformat(),
                  reference_end=prices.index[-1].date().isoformat(), reference_sha256=digest(reference),
                  historical_prior_generation="Unverified. The timestamp records this protocol freeze.",
                  protocol=PROTOCOL, calendar=calendar_metadata(),
                  files={str(path): digest(path) for path in protocol_files()})
    with manifest.open("x", encoding="utf8") as handle:
        json.dump(record, handle, indent=2)


def verify_extension(reference, extension):
    if (not isinstance(extension.index, pd.DatetimeIndex) or extension.index.tz is not None
            or not extension.index.is_monotonic_increasing or not extension.index.is_unique
            or not extension.index.equals(extension.index.normalize())):
        raise ValueError("Extension must have unique, increasing date-only price rows")
    if set(extension.columns) != set(reference.columns):
        raise ValueError("Extension columns differ from the frozen universe")
    extension = extension.loc[:, reference.columns]
    try:
        pd.testing.assert_frame_equal(reference, extension.iloc[:len(reference)],
                                      check_dtype=False, check_exact=True, check_freq=False,
                                      check_index_type=False, check_names=False)
    except AssertionError as exc:
        raise ValueError("Extension changes the frozen price history") from exc
    if not np.isfinite(extension.to_numpy()).all() or (extension.drop(columns="^IRX") <= 0).any().any():
        raise ValueError("Extension has invalid prices or risk-free rates")
    return extension


def forward(reference_path, extended_path, manifest, out, through=None):
    record = json.loads(manifest.read_text(encoding="utf8"))
    stamp = datetime.fromisoformat(record["frozen_at_utc"])
    if (stamp.utcoffset() != timezone.utc.utcoffset(stamp)
            or stamp > datetime.now(timezone.utc)
            or record["evaluation_after"] != stamp.date().isoformat()
            or record["protocol"] != PROTOCOL or record.get("calendar") != calendar_metadata()
            or record["reference_sha256"] != digest(reference_path)
            or record["files"] != {str(path): digest(path) for path in protocol_files()}):
        raise ValueError("Freeze manifest differs from the current protocol or reference")
    cfg, reference = inputs(reference_path)
    extension = pd.read_parquet(extended_path)
    extension = verify_extension(reference, extension)
    extension.index = extension.index.as_unit("ns").rename("date")
    sessions = verify_trading_sessions(reference.index, extension.index, through)
    cutoff = pd.Timestamp(record["evaluation_after"])
    gap = cfg["horizon_days"] + cfg["embargo_days"]
    if (extension.index > cutoff).sum() <= cfg["horizon_days"]:
        raise ValueError("No post-freeze decision has a settled five-session target in this data")
    outputs, comparisons = {}, []
    with threadpool_limits(limits=1):
        for features in PROTOCOL["features"]:
            dates, x, y, names, scores = panel(cfg, extension, features)
            first = dates.searchsorted(cutoff, side="right")
            if first < PROTOCOL["train_days"] + gap:
                raise ValueError("Insufficient point-in-time training history")
            for mode in PROTOCOL["priors"]:
                pred = []
                penalties = divisor("ridge", prior(scores, names, mode, -1), 1.,
                                    cfg["statsformer"]["epsilon"])
                for start in range(first, len(dates), PROTOCOL["refit_days"]):
                    stop = start - gap
                    train = slice(stop-PROTOCOL["train_days"], stop)
                    test = slice(start, start+PROTOCOL["refit_days"])
                    prepared = prepare(x[train], y[train], x[test], gap)
                    pred.append(coordinates("ridge", prepared, penalties)[0].reshape(-1, y.shape[1]))
                frame = pd.DataFrame(np.vstack(pred), index=dates[first:], columns=sorted(cfg["universe"]))
                daily = realized(targets(frame), extension, cfg["horizon_days"], complete=True)
                loss = pd.DataFrame(dict(daily_mse=np.mean((frame.to_numpy()-y[first:])**2, axis=1),
                                         rank_ic=ic(frame, y[first:])), index=frame.index)
                outputs[features, mode] = (frame, daily, loss)
            if len(loss) > 10 and len(daily) > 10:
                comparisons.append(comparison(features, outputs[features, "real"][1:],
                                               outputs[features, "uniform"][1:], cfg["phase4"]))
    out.mkdir(parents=True, exist_ok=False)
    for (features, mode), tables in outputs.items():
        for name, table in zip(("forecasts", "returns", "loss"), tables):
            table.to_csv(out / f"{features}_{mode}_{name}.csv")
    if comparisons:
        pd.DataFrame(comparisons).to_csv(out / "comparisons.csv", index=False)
    (out / "manifest.json").write_text(json.dumps(dict(freeze_sha256=digest(manifest),
        extended_prices_sha256=digest(extended_path), protocol=record, comparisons=len(comparisons),
        calendar_checked_through=pd.Timestamp(through or extension.index[-1]).date().isoformat(),
        checked_appended_sessions=len(sessions)),
        indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=Path("data/prices.parquet"))
    parser.add_argument("--manifest", type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--freeze", action="store_true")
    group.add_argument("--extended-prices", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--through", type=date.fromisoformat,
                        help="Expected coverage through this completed-session date (YYYY-MM-DD).")
    args = parser.parse_args()
    if args.freeze:
        if args.through is not None:
            parser.error("--through applies only when evaluating extended prices")
        freeze(args.reference, args.manifest)
    else:
        if args.out is None:
            parser.error("--out is required with --extended-prices")
        forward(args.reference, args.extended_prices, args.manifest, args.out, args.through)
