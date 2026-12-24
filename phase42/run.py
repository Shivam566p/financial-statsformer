"""Run isolated Phase 4.2 controls against the frozen Phase 4.1 sample."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from phase41.data import digest, inputs, panel, prior
from phase41.models import prepare
from phase41.portfolio import targets, realized, ic
from .models import (PLANTED_PRIOR, PLANTED_SEED, RIDGE_GRID, SCREEN_SIZE, block_inverted,
                     block_shuffled, coefficient_metrics, coordinates, divisor, planted_feature,
                     screened, shared_columns, stacked, with_redundancy)

# Positive-control correlations between the planted feature and the target, in percent.
PLANTED_STRENGTHS = (3, 10)

FEATURE_SETS = ("core_9", "high_dim_51")


def jobs(shuffles, fast, lightgbm):
    for features in FEATURE_SETS:
        for family in ("lasso", "ridge"):
            for mode in ("real", "uniform", "inverted"):
                yield features, "fixed", family, mode, -1, 63, 504
            for seed in range(shuffles):
                yield features, "fixed", family, "shuffled", seed, 63, 504
        for family in ("ridge", "elasticnet", *(("lightgbm",) if lightgbm else ())):
            yield features, "baseline", family, "uniform", -1, 63, 504
        for mode in ("real", "uniform"):
            yield features, "stack", "stack", mode, -1, 63, 504
            if fast:
                yield features, "stack", "stack", mode, -1, 21, 504
        yield features, "no_safeguard", "stack", "real", -1, 63, 504
    for window in (63, 126, 252):
        for mode in ("real", "uniform", "inverted"):
            yield "high_dim_51", "fixed", "ridge", mode, -1, 63, window
    for mode in ("real", "uniform"):
        yield "high_dim_51", "redundant", "ridge", mode, -1, 63, 504
    for mode in ("llm", "correlation"):
        yield "high_dim_51", "screen", "ridge", mode, -1, 63, 504
    for seed in range(shuffles):
        yield "high_dim_51", "screen", "ridge", "random", seed, 63, 504
    # Positive control. The seed slot holds the planted correlation in percent.
    for strength in PLANTED_STRENGTHS:
        for mode in ("real", "uniform", "misled"):
            yield "high_dim_51", "planted", "ridge", mode, strength, 63, 504
        for mode in ("real", "uniform"):
            yield "high_dim_51", "planted", "stack", mode, strength, 63, 504


def lightgbm_fit(x, y, v, gap, feature_names):
    from lightgbm import LGBMRegressor
    from phase41.models import splits

    def learner(leaves, estimators):
        return LGBMRegressor(objective="regression", n_estimators=estimators,
                             learning_rate=.03, max_depth=3, num_leaves=leaves,
                             min_child_samples=50, subsample=.8, subsample_freq=1,
                             colsample_bytree=.8, reg_alpha=1., reg_lambda=10.,
                             random_state=42, n_jobs=1, verbosity=-1)

    started = perf_counter()
    n_assets, n_features = x.shape[1:]
    train = pd.DataFrame(x.reshape(-1, n_features), columns=feature_names)
    labels = y.ravel()
    candidates = []
    for leaves in (3, 7):
        for estimators in (100, 200):
            losses = []
            for stop, start, end in splits(len(x), 3, gap):
                model = learner(leaves, estimators)
                model.fit(train.iloc[:stop*n_assets], labels[:stop*n_assets])
                validation = slice(start*n_assets, end*n_assets)
                prediction = model.predict(train.iloc[validation], validate_features=True)
                losses.append(np.mean((prediction - labels[validation]) ** 2))
            candidates.append((np.mean(losses), leaves, estimators))
    _, leaves, estimators = min(candidates)
    model = learner(leaves, estimators)
    model.fit(train, labels)
    fit_seconds = perf_counter() - started
    started = perf_counter()
    test = pd.DataFrame(v.reshape(-1, n_features), columns=feature_names)
    pred = model.predict(test, validate_features=True)
    return pred, None, dict(fit_seconds=fit_seconds, predict_seconds=perf_counter()-started,
                            num_leaves=leaves, n_estimators=estimators)


def job(args):
    out, prices, spec, *rest = args
    target_kind = rest[0] if rest else "raw"
    features, experiment, family, mode, seed, step, window = spec
    name = "_".join(map(str, spec))
    with threadpool_limits(limits=1):
        cfg, px = inputs(prices)
        dates, x, y, names, score_map = panel(cfg, px, features)
        if target_kind == "demeaned":
            # Train and score against each date's cross-sectional deviation.
            # Ranks, IC and realized P&L are unchanged by this shift.
            y = y - y.mean(axis=1, keepdims=True)
        elif target_kind != "raw":
            raise ValueError(f"Unknown target {target_kind}")
        gap = cfg["horizon_days"] + cfg["embargo_days"]
        first = cfg["default_train_window"] + gap
        real = prior(score_map, names, "real", -1)
        if experiment == "planted":
            x = np.concatenate([x, planted_feature(y, seed / 100)[..., None]], axis=-1)
            names = names + ["planted_signal"]
            if mode == "uniform":
                scores = np.ones(len(names))
            else:
                scores = np.r_[real, PLANTED_PRIOR[mode]]
            real = np.r_[real, PLANTED_PRIOR["real"]]
        elif experiment == "screen":
            scores = None
        elif mode == "shuffled":
            # Permute within per-ETF and shared macro blocks separately.
            scores = block_shuffled(score_map, names, seed, shared_columns(x))
        elif mode == "inverted":
            scores = block_inverted(score_map, names, shared_columns(x))
        else:
            scores = prior(score_map, names, mode, seed)
        if experiment == "redundant":
            x = with_redundancy(x)
            names += [f"duplicate_{column}" for column in names[:15]]
            scores = np.r_[scores, scores[:15]]
            real = np.r_[real, real[:15]]
        predictions, logs = [], []
        for fold, start in enumerate(range(first, len(dates), step)):
            end = start - gap
            train, target = x[end-window:end], y[end-window:end]
            test = x[start:start+step]
            started = perf_counter()
            if family == "stack":
                pred, coef, info = stacked(train, target, test, scores, cfg, experiment != "no_safeguard")
            elif family == "lightgbm":
                pred, coef, info = lightgbm_fit(train, target, test, gap, names)
            else:
                indices = np.arange(x.shape[-1])
                if experiment == "screen":
                    prepared, indices = screened(train, target, test, gap, mode, real, seed)
                    # Fold-local feature identities can differ from the outer
                    # selection. Ordinary Ridge gives each screened column the
                    # same penalty in both inner tuning and the outer fit.
                    div = np.ones(len(indices))
                else:
                    prepared = prepare(train, target, test, gap)
                    div = divisor(family, scores, 1., cfg["statsformer"]["epsilon"])
                preparation = perf_counter() - started
                pred, compact, info = coordinates(family, prepared, div)
                info["fit_seconds"] += preparation
                coef = np.zeros(x.shape[-1])
                coef[indices] = compact
                info["n_input_features"] = len(indices)
            if coef is not None:
                info.update(coefficient_metrics(coef, train, names, real))
            predictions.append(pred.reshape(-1, y.shape[1]))
            logs.append(dict(fold=fold, train_start=dates[end-window], train_end=dates[end-1],
                             test_start=dates[start], test_end=dates[min(start+step, len(dates))-1], **info))
        truth = y[first:]
        prediction = np.vstack(predictions)
        if prediction.shape != truth.shape or not np.isfinite(prediction).all():
            raise ValueError(f"Incomplete predictions: {name}")
        frame = pd.DataFrame(prediction, index=dates[first:], columns=sorted(cfg["universe"]))
        daily = realized(targets(frame), px, cfg["horizon_days"], complete=True)
        if target_kind == "demeaned":
            # Score the cross-sectional part only. A common daily level in the
            # forecast never reaches the dollar-neutral portfolio.
            prediction = prediction - prediction.mean(axis=1, keepdims=True)
        metrics = pd.DataFrame(dict(daily_mse=np.mean((prediction-truth)**2, axis=1),
                                    rank_ic=ic(prediction, truth)), index=frame.index)
        for label, data in (("forecast", frame), ("daily", daily), ("loss", metrics), ("folds", pd.DataFrame(logs))):
            data.to_csv(out / name / f"{label}.csv", index=label != "folds")
    return name


def run(args):
    lightgbm = find_spec("lightgbm") is not None
    if args.require_lightgbm and not lightgbm:
        raise SystemExit("LightGBM is required for this run. Install phase42/requirements.txt first.")
    if args.workers < 1 or args.shuffles < 1:
        raise ValueError("Workers and shuffle count must be positive")
    inputs(args.prices)
    schedule = list(jobs(args.shuffles, not args.skip_fast, lightgbm))
    args.out.mkdir(parents=True, exist_ok=False)
    for spec in schedule:
        (args.out / "_".join(map(str, spec))).mkdir()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for name in pool.map(job, [(args.out, args.prices, spec, args.target) for spec in schedule]):
            print(name, flush=True)
    from .summarize import summarize
    summarize(args.out, schedule)
    files = [*Path("phase42").glob("*.py"), *Path("phase41").glob("*.py"),
             Path("configs/experiment.yaml"), Path("src/features.py"), Path("src/priors.py"),
             Path("phase42/requirements.txt"), *Path("data/priors_cache").glob("*.json")]
    info = dict(prices=digest(args.prices), lightgbm_refit=lightgbm,
                lightgbm_version=version("lightgbm") if lightgbm else None,
                screening_penalty="uniform", shuffles=args.shuffles,
                shuffle_scope="within per-ETF and shared-macro blocks",
                inverted_scope="within per-ETF and shared-macro blocks",
                target=args.target, screen_size=SCREEN_SIZE, screen_pool="per-ETF features",
                planted_strengths=[s / 100 for s in PLANTED_STRENGTHS], planted_prior=PLANTED_PRIOR,
                planted_seed=PLANTED_SEED,
                ridge_grid=[float(a) for a in RIDGE_GRID],
                fast_refit=not args.skip_fast, jobs=len(schedule), workers=args.workers,
                inputs={str(path): digest(path) for path in files})
    (args.out / "manifest.json").write_text(json.dumps(info, indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prices", type=Path, default=Path("data/prices.parquet"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--shuffles", type=int, default=49)
    parser.add_argument("--skip-fast", action="store_true")
    parser.add_argument("--target", choices=["demeaned", "raw"], required=True,
                        help="demeaned (preregistered primary) trains on each date's cross-sectional "
                             "deviation; raw reproduces the earlier runs.")
    parser.add_argument("--require-lightgbm", action="store_true",
                        help="Fail before starting if the fresh LightGBM baseline cannot run.")
    run(parser.parse_args())
