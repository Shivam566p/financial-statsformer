# Superseded results

The files in this folder came from the original pipeline in `src/` and `scripts/`. They are kept for traceability only. **Do not cite them as findings.**

The original pipeline had evaluation errors that the later phases fixed:

- Baseline Ridge was tuned with leave-one-out cross-validation over rows. Overlapping 5-day labels and same-date ETF rows leaked between training and validation.
- Inner tuning folds split by row, without a purge gap.
- Validation data entered the feature scaler.
- The P&L join dropped the first rank-IC observation, and residual noise in near-constant forecasts was scaled up to a full position.
- Opening and closing trades, position drift and starting wealth in drawdowns were not modeled.

See [`phase41/README.md`](../phase41/README.md) for the full list of errors and their replacements. Current results are written outside the repository by `phase42/run.py` and summarized in the top-level [`README.md`](../README.md).
