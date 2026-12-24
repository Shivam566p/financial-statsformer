# Phase 4.2 final run: preregistered analysis plan

Written 2026-12-24, before the final run. The commit that adds this file, and its push to GitHub, timestamp the plan. The results are reported as specified here, whatever they show.

## What was already seen

- Two complete runs used a raw excess-return target: `phase42_results_20261224_134933` with the original controls, and `phase42_results_v2` with block shuffles and the wider Ridge grid. Their results are known. Neither run is used as the primary analysis.
- Before this plan was committed, a software check ran five jobs on the new demeaned target: positive-control Ridge (real and misled prior, ρ = 0.10), high-dimensional Ridge with block-inverted priors, one random screen, and the LLM screen. No primary comparison below was computed on the demeaned target before this commit.

## Fixed design for the final run

| Item | Setting |
|---|---|
| Command | `python -B -m phase42.run --out ../phase42_results_final --workers 6 --require-lightgbm --target demeaned` |
| Target | Each ETF's 5-day excess return minus that day's cross-sectional mean. MSE is scored on day-demeaned forecasts. |
| Data, features, priors | Frozen price file (SHA-256 `30dd504a…`), `core_9` and `high_dim_51` features, cached LLM priors, unchanged |
| Walk-forward | 504-session training window, 63-session refits, 10-session purge gap, 3 purged inner tuning folds |
| Ridge grid | `logspace(7, -1, 17)`; Lasso and Elastic Net grids unchanged |
| Shuffled priors | 49 permutations, made within the per-ETF block and within the shared-macro block separately |
| Inverted priors | Reversed within each block |
| Screens | 8 features from the 15 per-ETF features; LLM top 8, training-only correlation top 8, 49 random draws |
| Positive control | A planted feature with correlation ρ ∈ {0.03, 0.10} to the standardized cross-sectional target. Prior score 0.9 (real), equal scores (uniform) or 0.0 (misled). |
| Trading | Dollar-neutral, 1/5 position slices held 5 days, 5 bps per unit traded |
| Inference | Moving-block bootstrap (block length 10, 2,000 draws, seed 42), Newey–West HAC lag 5, Benjamini–Yekutieli adjustment |

## Primary hypotheses

**H1. Signal versus chance.** For each feature set, fixed Ridge at temperature 1 with the real LLM priors outperforms the 49 block-shuffled priors. Outcomes are the one-sided permutation p-values for net Sharpe (`p_sharpe`) and mean MSE (`p_mse`) in `shuffle_tests.csv`. That gives four tests: two feature sets × two metrics.

**H2. LLM contribution inside Statsformer.** For each feature set, the full stack with real priors beats the same stack with uniform priors. The outcome is the HAC p-value on the daily net-return difference (`return_hac_p`) in `comparisons.csv` for `<feature set>: stack real vs uniform`. The bootstrap Sharpe interval is reported alongside. That gives two tests.

**Decision rule.** Benjamini–Yekutieli over the six primary tests at α = 0.05. A hypothesis is supported for a feature set only if its adjusted p-value is below 0.05 and the effect favors real priors.

## Positive control (validity check)

The design counts as able to detect a prior benefit if, at ρ = 0.10, fixed Ridge with the real prior beats the misled prior: HAC p < 0.05 on the daily net-return difference, in favor of real. If this check fails, the primary results are reported as uninformative, not as negative.

## Secondary and exploratory

Everything else is exploratory and reported without confirmatory claims: Lasso shuffle tests, block-inverted comparisons, the safeguard test, baselines (Ridge, Elastic Net, LightGBM), the 21- vs 63-day refit and event tests, screens (including the LLM-versus-random-screen permutation test), redundancy, window sweeps, timing and sparsity. The earlier raw-target runs are reported as a sensitivity analysis.

## Commitments

- No further changes to the design, code or analysis before reporting this run.
- All primary results are reported, including null and unfavorable ones.
- Known limitation: the LLM priors were generated after the test period (cached 2026-12-23), so the historical tests are retrospective. Only the frozen forward protocol in `phase42/forward.py` gives truly out-of-sample evidence.
