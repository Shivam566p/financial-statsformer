"""Matched controls using the Phase 4.1 training and solver primitives."""

from time import perf_counter

import numpy as np

from experiments.phase41.models import FeaturePriorTS, meta, path, prepare, scale, splits

# 1e5 was too small to shrink Ridge toward the null forecast; extend to 1e7.
PHASE41_RIDGE_GRID = np.logspace(5, -1, 13)
RIDGE_GRID = np.logspace(7, -1, 17)
# same short-sample fallback as phase41
RIDGE_FALLBACK = 100.


def penalty_grid(family, ridge_grid=RIDGE_GRID):
    if family == "ridge":
        return np.asarray(ridge_grid, dtype=float)
    return np.logspace(-1, -5, 12 if family == "elasticnet" else 15)


def tuned(family, prepared, div, ridge_grid=RIDGE_GRID):
    """phase41 tuned() with a configurable Ridge grid.

    grid_edge: +1 if the largest penalty was picked, -1 if the smallest, else 0.
    """
    full, parts = prepared
    grid = penalty_grid(family, ridge_grid)
    ratios = [.1, .5, .9] if family == "elasticnet" else [1.]
    attempts = {"lars_retries": 0}
    fallback = RIDGE_FALLBACK if family == "ridge" else float(grid[len(grid)//2])
    best = (np.inf, fallback, ratios[len(ratios)//2])
    if len(parts) >= 2:
        for ratio in ratios:
            loss = np.zeros(len(grid))
            for sample, y in parts:
                pred = path(family, sample + (attempts,), div, grid, ratio)
                loss += np.mean((pred - y[:, None])**2, axis=0)
            j = int(np.argmin(loss))
            if loss[j] < best[0]:
                best = (loss[j], float(grid[j]), ratio)
    _, alpha, ratio = best
    pred = path(family, full + (attempts,), div, np.array([alpha]), ratio)[:, 0]
    tuned_here = len(parts) >= 2
    edge = 0
    if tuned_here and alpha == grid.max():
        edge = 1
    elif tuned_here and alpha == grid.min():
        edge = -1
    return pred, dict(**attempts, alpha=alpha, l1_ratio=None if family == "ridge" else ratio,
                      tuning_splits=len(parts) if tuned_here else 0, grid_edge=edge)


def shared_columns(x):
    """Columns that are identical across assets on every date (macro features)."""
    return np.ptp(x, axis=1).max(axis=0) == 0


def block_shuffled(score_map, names, seed, shared):
    """Shuffle prior scores separately within the per-asset and shared blocks.

    With no shared columns this matches phase41.data.prior(..., "shuffled", seed).
    """
    keys = list(score_map)
    shared_names = {n for n, s in zip(names, shared) if s}
    if set(keys) != set(names):
        raise ValueError("Prior keys differ from feature names")
    vals = np.array([score_map[k] for k in keys], dtype=float)
    rng = np.random.default_rng(seed)
    for block in (False, True):
        pos = np.array([i for i, k in enumerate(keys) if (k in shared_names) == block], dtype=int)
        if len(pos):
            vals[pos] = rng.permutation(vals[pos])
    mapping = dict(zip(keys, vals))
    return np.array([mapping[c] for c in names])


def block_inverted(score_map, names, shared):
    """Invert prior scores separately within the per-asset and shared blocks."""
    if set(score_map) != set(names):
        raise ValueError("Prior keys differ from feature names")
    vals = np.array([score_map[c] for c in names], dtype=float)
    for block in (False, True):
        mask = np.asarray(shared) == block
        if mask.any():
            vals[mask] = vals[mask].min() + vals[mask].max() - vals[mask]
    return vals


# positive control
PLANTED_PRIOR = {"real": .9, "misled": 0.}
PLANTED_SEED = 2027


def planted_feature(y, rho, seed=PLANTED_SEED):
    """Noisy copy of the cross-sectional target with correlation rho.

    Uses the row's own future label on purpose (it's a positive control, not a feature).
    """
    s = y - y.mean(axis=1, keepdims=True)
    s = s / s.std(axis=1, keepdims=True)
    noise = np.random.default_rng(seed).standard_normal(y.shape)
    return rho * s + np.sqrt(1 - rho**2) * noise


def divisor(family, scores, temperature, epsilon):
    if np.ptp(scores) == 0:
        return np.ones(len(scores))
    penalties = FeaturePriorTS(scores, temperature=temperature, epsilon=epsilon).get_penalty()
    return np.sqrt(penalties) if family == "ridge" else penalties


def coordinates(family, prepared, div, ridge_grid=RIDGE_GRID):
    """Recover final standardized coefficients without changing tuning."""
    train_x, train_y, validation_x, intercept = prepared[0]
    compact = (train_x, train_y, np.eye(len(div)), 0.)
    started = perf_counter()
    coef, info = tuned(family, (compact, prepared[1]), div, ridge_grid)
    fit_seconds = perf_counter() - started
    started = perf_counter()
    pred = validation_x @ coef + intercept
    return pred, coef, dict(info, fit_seconds=fit_seconds,
                            predict_seconds=perf_counter() - started)


# screens pick from the 15 per-asset features only
SCREEN_SIZE = 8


def selected_features(x, y, rule, scores, seed, size):
    pool = ~shared_columns(x)
    if size > pool.sum():
        raise ValueError("Screen budget exceeds the per-asset feature pool")
    if rule == "llm":
        ranks = scores
    elif rule == "random":
        ranks = np.random.default_rng(seed).random(x.shape[-1])
    elif rule == "correlation":
        x = x.reshape(-1, x.shape[-1])
        x = x - x.mean(axis=0)
        y = y.ravel() - y.mean()
        norm = np.linalg.norm(x, axis=0) * np.linalg.norm(y)
        ranks = np.divide(abs(x.T @ y), norm, out=np.zeros(len(norm)), where=norm > 0)
    else:
        raise ValueError(f"Unknown selection rule {rule}")
    ranks = np.where(pool, ranks, -np.inf)
    return np.sort(np.argsort(-ranks, kind="stable")[:size])


def screened(x, y, v, gap, rule, scores, seed, size=SCREEN_SIZE):
    chosen = selected_features(x, y, rule, scores, seed, size)
    samples = []
    for stop, start, end in splits(len(x), 3, gap):
        cols = selected_features(x[:stop], y[:stop], rule, scores, seed, size)
        samples.append((scale(x[:stop, :, cols], y[:stop], x[start:end, :, cols]),
                        y[start:end].ravel()))
    return (scale(x[:, :, chosen], y, v[:, :, chosen]), samples), chosen


def with_redundancy(x):
    """Append 15 pre-specified near-duplicates; leave original columns intact."""
    return np.concatenate([x, x[..., :15] + .01 * x[..., 15:30]], axis=-1)


def stacked(x, y, v, scores, cfg, use_safeguard, ridge_grid=RIDGE_GRID):
    started = perf_counter()
    gap = cfg["horizon_days"] + cfg["embargo_days"]
    options = cfg["statsformer"]
    blocks = splits(len(x), options["inner_folds"], gap)
    samples = [prepare(x[:stop], y[:stop], x[start:end], gap)
               for stop, start, end in blocks]
    truth = np.concatenate([y[start:end].ravel() for _, start, end in blocks])
    final = prepare(x, y, v, gap)
    candidates = {}
    columns = []
    keys = []
    temperatures = options["temperatures"] if use_safeguard else [t for t in options["temperatures"] if t]
    for family in ("lasso", "ridge"):
        for temperature in temperatures:
            div = divisor(family, scores, temperature, options["epsilon"])
            key = (family, div.tobytes())
            if key not in candidates:
                cv = [tuned(family, sample, div, ridge_grid)[0] for sample in samples]
                candidates[key] = (div, np.concatenate(cv))
            columns.append(candidates[key][1])
            keys.append(key)
    weights, log = meta(np.column_stack(columns), truth)
    coef = np.zeros(x.shape[-1])
    used = {}
    for weight, key in zip(weights, keys):
        if weight:
            if key not in used:
                used[key] = coordinates(key[0], final, candidates[key][0], ridge_grid)[1]
            coef += weight * used[key]
    fit_seconds = perf_counter() - started
    started = perf_counter()
    pred = final[0][2] @ coef + final[0][3]
    return pred, coef, dict(status=log["status"], fit_seconds=fit_seconds,
                            predict_seconds=perf_counter() - started)


def coefficient_metrics(coef, x, names, real_scores):
    keep = abs(coef) > 1e-10
    correlation = np.nan
    if keep.sum() > 1:
        columns = x[..., keep].reshape(-1, keep.sum())
        columns = columns[:, columns.std(axis=0) > 1e-12]
        if columns.shape[1] > 1:
            matrix = np.corrcoef(columns, rowvar=False)
            correlation = np.abs(matrix[np.triu_indices(len(matrix), 1)]).mean()
    mass = abs(coef).sum()
    top = np.argsort(-real_scores, kind="stable")[:10]
    return dict(n_features=len(coef), nonzero_1e10=int(keep.sum()),
                nonzero_1e6=int((abs(coef) > 1e-6).sum()),
                nonzero_1e4=int((abs(coef) > 1e-4).sum()),
                selected_mean_abs_corr=correlation, coef_l1=mass,
                coef_l2=np.linalg.norm(coef), top10_prior_share=abs(coef[top]).sum() / mass if mass else np.nan,
                selected_features="|".join(np.asarray(names)[keep]))
