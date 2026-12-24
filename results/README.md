# Results

## Current results: `phase42_final/`

Small summary tables from the preregistered final Phase 4.2 run, copied by `scripts/make_figures.py`:

| File | Contents |
|---|---|
| `summary.csv` | One row per model run: net and gross Sharpe, rank IC, MSE, turnover, fit time, sparsity |
| `comparisons.csv` | Paired comparisons with bootstrap intervals, Newey–West p-values and Benjamini–Yekutieli adjustment |
| `shuffle_tests.csv` | LLM priors vs 49 block-shuffled priors, and the LLM screen vs 49 random screens |
| `shock_tests.csv` | Event-window return differences relative to calm periods |
| `redundancy_interaction.csv` | Effect of 15 near-duplicate features under LLM vs uniform priors |
| `cost_sensitivity.csv` | Net Sharpe at 0–25 bps for the main models |
| `manifest.json` | Unmodified copy of the run manifest: code and input fingerprints at the `phase42-final` tag |

The full per-run outputs (296 folders of forecasts, daily returns and fold logs) stay outside the repository.

## Superseded results: everything else in this folder

The other files came from the original pipeline in `src/` and `scripts/`. They are kept for traceability only. **Do not cite them as findings.**

The original pipeline had evaluation errors that the later phases fixed:

- Baseline Ridge was tuned with leave-one-out cross-validation over rows. Overlapping 5-day labels and same-date ETF rows leaked between training and validation.
- Inner tuning folds split by row, without a purge gap.
- Validation data entered the feature scaler.
- The P&L join dropped the first rank-IC observation, and residual noise in near-constant forecasts was scaled up to a full position.
- Opening and closing trades, position drift and starting wealth in drawdowns were not modeled.
- The stacking weights were never saved, so the weight-diagnostics table was empty. That empty file has been removed, and `src/sweeps.py` now records the weights for any future run.

Prediction dumps (`*.parquet`) are not tracked. `phase2_oos_predictions.parquet` (1.7 MB) was untracked in this cleanup and remains available in git history, for example at the `phase42-final` tag.

See [`experiments/phase41/README.md`](../experiments/phase41/README.md) for the full list of errors and their replacements.
