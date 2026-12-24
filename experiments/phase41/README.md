# Phase 4.1 · Repaired ETF benchmark

This is a separate, additive package for the financial-statsformer repository at 58485f9. The original runner and tables stay intact. All commands run in the repository root. The new entry points are `experiments.phase41.fit` for estimation and `experiments.phase41.run` for scoring. The old `scripts.run_benchmarks` still runs the original experiment.

## Install once

Choose one installation method. Apply the supplied patch from the repository root, or copy the entire phase41 directory from the code ZIP next to src, configs and scripts. Both methods install identical code. The patch creates only new files. The data and result archive belongs outside the repository.

```powershell
git switch -c phase41-corrections
git apply --check .\phase41.patch
git apply .\phase41.patch
conda create -n statsformer41 python=3.12 pip
conda activate statsformer41
python -m pip install -e ".[dev]"
python -B -m unittest experiments.phase41.test_repairs -v
```

The pinned environment matches the audit runtime. The original Python 3.11 lock was not used. The new runner reads the existing feature generator and prior class. It never downloads prices or retrains LightGBM. Its two unchanged LightGBM forecasts come from the supplied ZIP. Place that ZIP in the repository root for the examples. Keep the original parquet at data/prices.parquet. All commands reject reused output directories. Choose a new sibling path for each repetition.

## Isolate the accounting error

```powershell
python -B -m experiments.phase41.run --artifacts phase4_artifacts.zip --out ../phase41_replay
```

This scores 32 archived models. It validates keys and actual labels for each date and ETF against frozen prices. The archive must contain only the expected 90 CSVs. Windows backslashes and ordinary ZIP separators are both supported. No extraction is necessary.

## Refit and evaluate everything

```powershell
python -B -m experiments.phase41.fit --workers 2 --out ../phase41_fit
python -B -m experiments.phase41.run --artifacts phase4_artifacts.zip --fit ../phase41_fit --out ../phase41_results
```

This computes 42 unique fits across windows and inserts the two archived LightGBM benchmarks during scoring. The repeated 504-day window reuses the main fit. The output directory contains a manifest of the local inputs and model files. The analysis verifies input and output fingerprints. Do not mix runs. The included results can be read without rerunning. To regenerate results on a different checkout, run fit and analysis there as a pair because line endings can change file fingerprints.

## What each stage means

| Stage | Forecasts | Trading treatment | Daily returns | IC observations including inactive dates |
|---|---|---|---:|---:|
| original | Saved | Original archived daily P&L | 1,649 | 1,649 |
| guard | Saved | Neutrality guard only, original cost boundaries | 1,649 | 1,650 |
| complete | Saved | Guard, equal tranches, drift, opening, maturity, closing | 1,654 | 1,650 |
| refit_guard | New linear and stacking fits | Same trading assumptions as guard | 1,649 | 1,650 |
| refit | New linear and stacking fits | Same trading assumptions as complete | 1,654 | 1,650 |

All rows use initial wealth 1 for drawdown and the exact mean-return break-even rate. The historical Sharpe comparison is unchanged by these two reporting fixes. In original rows, flat counts cover all 1,650 predictions, while the legacy IC join omits the first. Original-stage corrections to drawdown and break-even are deliberate. The complete versions are a design sensitivity. A tranche is 1/5 of gross allocation for five sessions. The target is rebalanced every close, pre-fee holdings drift with raw ETF returns, and the cost is 5 bps per dollar bought or sold. Transaction costs are a first-order deduction using pre-fee NAV. Opening cost is charged with the first return and closing cost with the last. There is no additional spread, borrow or impact model. Daily funding cancels under dollar neutrality. The strategy trades after the signal's lagged inputs are known. The last decision is December 10, 2026. The last settlement is December 17.

## Error map

The entries below identify the old functions and the replacement to call. No edits to the frozen code are needed. When eventually moving these repairs into src, migrate the functions with their callers and the associated tests together.

| Original location | Problem and exact replacement |
|---|---|
| src/backtest.py 49–56, src/sweeps.py 200–212 | Inconsistent activity and tiny residuals normalized to a full position. Use experiments/phase41/portfolio.py flat, targets and ic. A flat decision adds no new tranche. Existing holdings roll off. |
| src/backtest.py 55–90, src/sweeps.py 238–284 | Opening and closing trades omitted, allocation ramps and holdings drift unmodeled, initial wealth absent from peak. Use portfolio.realized with complete=True and portfolio.drawdown. Use run.score's exact break-even calculation. |
| src/sweeps.py 296–318 and 497–516 | P&L join dropped the first IC. Use portfolio.ic on the complete decision calendar and analysis.series on separately indexed realized returns. |
| src/statsformer_ts.py 107–120 and 199–255, src/models.py 23–40 | Row splits, nonchronological baseline Ridge and validation data in the scaler. Use models.splits, scale, prepare and tuned. All boundaries use whole dates. Each validation block begins after ten withheld dates. Every alpha uses mean validation MSE. |
| src/statsformer_ts.py 231–255, src/models.py 118–121 | Convergence warnings were hidden. models.path catches convergence failures, re-solves the same objective with LARS and checks its optimality conditions. The fit log records retries. |
| src/statsformer_ts.py 57–102, src/sweeps.py 184–194, src/analysis.py 313–352 | Missing weights and mislabeled uniform fallbacks. models.meta and predict return named weights, status, iterations, loss, entropy and full tuning history. fit.job persists each fold. run.score validates the eight weight columns. Use the fold start date to study regimes. |
| src/data_loader.py 12–42 | Cache could span the wrong dates or contain unbounded fills. data.inputs accepts the verified price checksum only. data.panel reconstructs targets and rejects incomplete panels. A different dataset requires its own validated version and a documented missing-price policy. |
| src/analysis.py 142–161 and 190–211 | Unchecked globs, partial coverage, duplicates and floating-point target joins. run.inventory and archived require a complete archive, unique date/ticker pairs, expected fold boundaries and independent agreement with price-derived labels. |
| src/analysis.py 142–161, src/sweeps.py 451–465 | A single forecast faced a ten-model average. analysis.average and run.score compare average individual seed losses and Sharpes separately from the ensemble. The ten individual seed comparisons are included. |
| src/analysis.py 29–46 and 201–232 | Degenerate HAC standard errors previously yielded p=1. analysis.hac returns missing for unidentified tests. analysis.contrast includes both return and IC sensitivity at lag 10, sample counts, HLN and paired bootstrap intervals. |
| src/analysis.py 260–285 | Last event truncated, empty slices missing. analysis.regimes checks both ends against observed coverage, retains empty slices, and separates return and forecast counts. |
| src/analysis.py 382–418 | Missing direct uniform tests and low-data interactions. run.score adds both with explicit family labels and paired resampling. analysis.adjust applies BY separately by stage, family and metric. |
| scripts/run_benchmarks.py 19–26 and src/sweeps.py 322–350, 472–519 | Shared output paths and hard-coded origin. fit.fit and run.score refuse to reuse directories. fit.job pins common test blocks by date index from the longest window. No quick-run files enter the full experiment. |
| src/features.py 21–48 and 71–80 | The 36 common features cannot directly differentiate ETFs in a linear cross-section. Keep their original definition for comparability. Report the two effective uniform learners, matched baselines and IC separately from pooled loss. Interactions would be a new experiment. |
| data/priors_cache and src/priors.py 249–256 | Original provenance cannot be reconstructed. fit.fit fingerprints prompts and scores and explicitly records the uncertainty. Preserve the full provider record, model revision, UTC time, generation prompt and response for new priors. Freeze before a future holdout. |

## Design choices to disclose

The stored prior vector order and the seed order match the original experiment. Uniform scores generate two distinct candidate fits across eight named slots. The simplex uses a scaled squared error objective and an analytic gradient. Diagnostic weights below or equal to 1e−8 are removed and the remaining weights renormalized. Ridge is solved using a spectral decomposition. Lasso and ElasticNet use descending penalty paths. The solver retry scales the response and L1 threshold together, then restores the coefficients. If fewer than two valid tuning blocks remain, the middle penalty grid value is used in advance. For Ridge it is 100 and for Lasso it is 0.001. The short sample fallback is a modeling choice. Other reasonable prespecified values could give different results.

The primary date-based prior comparison in the new analysis is real versus uniform and real versus mean individual seed, with real versus Ridge retained as a primary baseline. Inverted remains secondary alongside ElasticNet and LightGBM for continuity. The three prior comparisons per feature set can still be read together. BY adjusts return, IC and MSE in separate secondary families, uniform-baseline families and individual-seed families within each stage. Unadjusted MAE, lag 10, ensemble comparisons and window interactions are exploratory. Shuffled_mean retains the original mix of mean returns, mean daily IC and averaged predictions for loss. Mean_seed averages per-seed Sharpe, per-date losses, IC and return differentials. Moving-block samples are shared within each comparison and jointly across training lengths. Each date resamples the full cross-section. Return and IC intervals use their own calendars. A fold's return label follows the previous decision date. Tranches cross fold boundaries. The final fold is short.

For the optional architecture sensitivity, run fit with --method equal or with --method simplex --strength 0.1 in a fresh directory. Strength multiplies the squared distance from equal weights on the normalized loss scale. The example is illustrative. Fix it before evaluation or tune it using additional historical training data only. The supplied refit uses the unpenalized simplex. Future dates are needed for confirmation.

## Check the original numbers

```powershell
python -B -m experiments.phase41.verify ../phase41_results
```

It needs a full Phase 4.1 output folder, so it is run by hand rather than in CI. It compares all 32 original performance summaries and all 12 paired tests against the committed raw and inference tables. It reports how many original drawdowns change when initial equity is included. If your build sums constant scores in a different order, exposure.csv flags the affected reconstructions. The original and guarded Sharpes can still be compared using the saved return stream.
