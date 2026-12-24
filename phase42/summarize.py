"""Summarize matched trials with date-paired uncertainty."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control
import yaml

from phase41.analysis import blocks, hac, resample
from phase41.portfolio import sharpe


def read_frame(path):
    return pd.read_csv(path, index_col=0, parse_dates=[0], float_precision="round_trip")


def paired(a, b, idx):
    diff = np.asarray(a) - np.asarray(b)
    lo, hi = np.percentile(resample(diff, idx, False), [2.5, 97.5])
    return diff.mean(), lo, hi, hac(diff, lag=5)[1]


def comparison(label, a, b, options):
    ar, al = a
    br, bl = b
    if not ar.index.equals(br.index) or not al.index.equals(bl.index):
        raise ValueError(f"Calendar mismatch: {label}")
    ri, li = blocks(len(ar), options), blocks(len(al), options)
    asharpe = resample(ar.net.to_numpy(), ri, True)
    bsharpe = resample(br.net.to_numpy(), ri, True)
    sr_lo, sr_hi = np.nanpercentile(asharpe - bsharpe, [2.5, 97.5])
    mse, mse_lo, mse_hi, mse_p = paired(al.daily_mse, bl.daily_mse, li)
    ret, ret_lo, ret_hi, ret_p = paired(ar.net, br.net, ri)
    return dict(comparison=label, net_sharpe_diff=sharpe(ar.net)-sharpe(br.net),
                sharpe_lo=sr_lo, sharpe_hi=sr_hi, mse_diff=mse, mse_lo=mse_lo,
                mse_hi=mse_hi, mse_hac_p=mse_p, mean_return_diff=ret, return_lo=ret_lo,
                return_hi=ret_hi, return_hac_p=ret_p, n_decision_dates=len(al),
                n_return_dates=len(ar))


def regime_contrast(label, a, b, options):
    if not a.index.equals(b.index):
        raise ValueError("Regime comparisons require identical dates")
    dates = a.index
    windows = {name: (dates >= start) & (dates <= end)
               for name, (start, end) in options["event_windows"].items()}
    event = np.logical_or.reduce(list(windows.values()))
    idx = blocks(len(a), options)
    ret = (a.net - b.net).to_numpy()
    sample = ret[idx]
    for name, mask in {**windows, "events": event,
                       "events_excluding_2022": event & (dates.year != 2022)}.items():
        # Resample the entire calendar with its event labels, then split.
        # This keeps the gaps between disjoint events intact.
        selected = mask[idx]
        event_n = selected.sum(axis=1)
        calm = (~event)[idx]
        calm_n = calm.sum(axis=1)
        valid = (event_n > 0) & (calm_n > 0)
        effect = (sample * selected).sum(axis=1)[valid] / event_n[valid]
        effect -= (sample * calm).sum(axis=1)[valid] / calm_n[valid]
        lo, hi = np.percentile(effect, [2.5, 97.5])
        yield dict(comparison=label, window=name, days=int(mask.sum()),
                   valid_draws=int(valid.sum()), descriptive=int(mask.sum()) < 120,
                   first_observed=dates[mask].min(), last_observed=dates[mask].max(),
                   candidate_sharpe=sharpe(a.net[mask]), control_sharpe=sharpe(b.net[mask]),
                   excess_return_bps=ret[mask].mean()*1e4,
                   excess_vs_calm_bps=(ret[mask].mean()-ret[~event].mean())*1e4,
                   interaction_lo_bps=lo*1e4, interaction_hi_bps=hi*1e4)


def permutation_row(fs, learner, candidate, null):
    """One-sided Monte Carlo p-values for a candidate against a list of null runs."""
    real_sharpe, real_mse = sharpe(candidate[0].net), candidate[1].daily_mse.mean()
    null_sharpe = np.array([sharpe(daily.net) for daily, _ in null])
    null_mse = np.array([loss.daily_mse.mean() for _, loss in null])
    valid = np.isfinite(null_sharpe)
    return dict(feature_set=fs, learner=learner, shuffles=len(null),
                real_mse=real_mse, shuffled_mean_mse=null_mse.mean(),
                real_sharpe=real_sharpe, shuffled_mean_sharpe=np.nanmean(null_sharpe),
                p_mse=(1+(null_mse <= real_mse).sum())/(1+len(null)),
                valid_sharpe_shuffles=valid.sum(),
                p_sharpe=(1+(null_sharpe[valid] >= real_sharpe).sum())/(1+valid.sum())
                if np.isfinite(real_sharpe) and valid.any() else np.nan)


def summarize(out, schedule):
    options = yaml.safe_load(Path("configs/experiment.yaml").read_text())["phase4"]
    data, overview, all_folds = {}, [], []
    for spec in schedule:
        features, experiment, family, mode, seed, step, window = spec
        name = "_".join(map(str, spec))
        daily, loss = [read_frame(out / name / f"{item}.csv") for item in ("daily", "loss")]
        folds = pd.read_csv(out / name / "folds.csv").assign(run=name)
        all_folds.append(folds)
        data[spec] = (daily, loss)
        stats = {f"mean_{field}": folds[field].mean() for field in
                 ("nonzero_1e10", "nonzero_1e6", "nonzero_1e4", "selected_mean_abs_corr",
                  "top10_prior_share", "n_input_features") if field in folds}
        if "grid_edge" in folds:
            stats.update(upper_edge_folds=int((folds.grid_edge == 1).sum()),
                         lower_edge_folds=int((folds.grid_edge == -1).sum()))
        overview.append(dict(run=name, feature_set=features, experiment=experiment, learner=family,
                             prior=mode, seed=seed, refit_days=step, train_days=window, folds=len(folds),
                             mse=loss.daily_mse.mean(), rank_ic=loss.rank_ic.fillna(0).mean(),
                             net_sharpe=sharpe(daily.net), gross_sharpe=sharpe(daily.gross),
                             annual_turnover=252*daily.turnover.mean(),
                             median_fit_seconds=folds.fit_seconds.median(),
                             median_predict_seconds=folds.predict_seconds.median(), **stats))
    pd.DataFrame(overview).to_csv(out / "summary.csv", index=False)
    pd.concat(all_folds, ignore_index=True).to_csv(out / "fold_diagnostics.csv", index=False)
    comparisons, permutations, regime_rows, redundancy = [], [], [], []

    def compare(label, a, b):
        comparisons.append(comparison(label, data[a], data[b], options))

    for fs in ("core_9", "high_dim_51"):
        def stack(mode, step=63):
            return (fs, "stack", "stack", mode, -1, step, 504)

        compare(fs + ": safeguard", stack("real"), (fs, "no_safeguard", "stack", "real", -1, 63, 504))
        compare(fs + ": stack real vs uniform", stack("real"), stack("uniform"))
        for baseline in ("ridge", "elasticnet", "lightgbm"):
            control = (fs, "baseline", baseline, "uniform", -1, 63, 504)
            if control in data:
                compare(f"{fs}: stack real vs {baseline}", stack("real"), control)
                if baseline == "ridge":
                    regime_rows.extend(regime_contrast(f"{fs}: real vs ridge", data[stack("real")][0],
                                                        data[control][0], options))
        for mode in ("real", "uniform"):
            if stack(mode, 21) in data:
                label = f"{fs}: {mode} 21 vs 63"
                compare(label, stack(mode, 21), stack(mode))
                regime_rows.extend(regime_contrast(label, data[stack(mode, 21)][0],
                                                    data[stack(mode)][0], options))
        regime_rows.extend(regime_contrast(f"{fs}: real vs uniform 63", data[stack("real")][0],
                                            data[stack("uniform")][0], options))
        for family in ("lasso", "ridge"):
            def fixed(mode, window=504):
                return (fs, "fixed", family, mode, -1, 63, window)

            a = fixed("real")
            compare(f"{fs}: stack vs fixed {family} real", stack("real"), a)
            for mode in ("uniform", "inverted"):
                compare(f"{fs}: fixed {family} real vs {mode}", a, fixed(mode))
            null = [values for key, values in data.items() if key[:4] == (fs, "fixed", family, "shuffled")]
            permutations.append(permutation_row(fs, family, data[a], null))
            if fs == "high_dim_51" and family == "ridge":
                llm = (fs, "screen", "ridge", "llm", -1, 63, 504)
                screens = [values for key, values in data.items() if key[:4] == (fs, "screen", "ridge", "random")]
                if llm in data and screens:
                    permutations.append(permutation_row(fs, "screen_llm_vs_random", data[llm], screens))
                for window in (63, 126, 252):
                    compare(f"{fs}: fixed ridge real vs uniform, train {window}",
                            fixed("real", window), fixed("uniform", window))
                for mode in ("real", "uniform"):
                    compare(f"{fs}: redundant inputs, {mode}",
                        (fs, "redundant", "ridge", mode, -1, 63, 504), fixed(mode))
                for mode in ("llm", "correlation"):
                    compare(f"{fs}: screen {mode} vs full 51",
                        (fs, "screen", "ridge", mode, -1, 63, 504), fixed("uniform"))
                compare(f"{fs}: screen llm vs correlation",
                        (fs, "screen", "ridge", "llm", -1, 63, 504),
                        (fs, "screen", "ridge", "correlation", -1, 63, 504))
                loss = {}
                for mode in ("real", "uniform"):
                    loss[mode] = (data[(fs, "redundant", "ridge", mode, -1, 63, 504)][1].daily_mse
                                  - data[fixed(mode)][1].daily_mse)
                idx = blocks(len(loss["real"]), options)
                diff, lo, hi, p = paired(loss["real"], loss["uniform"], idx)
                redundancy.append(dict(feature_set=fs, real_mse_change=loss["real"].mean(),
                    uniform_mse_change=loss["uniform"].mean(), relative_mse_change=diff,
                    ci_lo=lo, ci_hi=hi, hac_p=p))

    # Positive control: a planted feature with known correlation to the target.
    for strength in sorted({spec[4] for spec in data if spec[1] == "planted"}):
        def planted(family, mode):
            return ("high_dim_51", "planted", family, mode, strength, 63, 504)

        label = f"positive_control: rho {strength/100:.2f}"
        for a, b, text in ((planted("ridge", "real"), planted("ridge", "uniform"), "fixed ridge real vs uniform"),
                           (planted("ridge", "real"), planted("ridge", "misled"), "fixed ridge real vs misled"),
                           (planted("stack", "real"), planted("stack", "uniform"), "stack real vs uniform"),
                           (planted("ridge", "uniform"), ("high_dim_51", "fixed", "ridge", "uniform", -1, 63, 504),
                            "fixed ridge uniform vs no planted feature")):
            if a in data and b in data:
                compare(f"{label} {text}", a, b)

    perms = pd.DataFrame(permutations)
    for field in ("p_mse", "p_sharpe"):
        valid = perms[field].notna()
        perms.loc[valid, field + "_by"] = false_discovery_control(perms.loc[valid, field], method="by")
    perms.to_csv(out / "shuffle_tests.csv", index=False)
    pairs = pd.DataFrame(comparisons)
    for metric in ("mse_hac_p", "return_hac_p"):
        for _, rows in pairs.groupby(pairs.comparison.str.split(":").str[0]):
            valid = rows.index[rows[metric].notna()]
            pairs.loc[valid, metric + "_by"] = false_discovery_control(pairs.loc[valid, metric], method="by")
    pairs.to_csv(out / "comparisons.csv", index=False)
    pd.DataFrame(redundancy).to_csv(out / "redundancy_interaction.csv", index=False)
    pd.DataFrame(regime_rows).to_csv(out / "shock_tests.csv", index=False)
