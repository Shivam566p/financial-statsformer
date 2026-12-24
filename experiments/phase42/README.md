# Phase 4.2 follow-up experiments

Run this package from the Statsformer repository root after applying Phase 4.1. It reads the frozen price data at `data/prices.parquet` and the existing prior cache. Outputs go into a new directory.

```bash
python -m pip install -e ".[dev]"
python -B -m unittest experiments.phase41.test_repairs experiments.phase42.test_experiments -v
python -B -m experiments.phase42.run --out ../phase42_results_final --workers 6 --require-lightgbm --target demeaned
```

The matched LightGBM fit uses the same outer dates and 504-session training windows, a ten-session label gap, and three purged inner MSE validation folds to choose tree size and count. Its forecasts go through the same portfolio and 5 bps cost code. Use `--require-lightgbm` to fail early if LightGBM is unavailable. Without the flag, the runner reports whether a fresh LightGBM fit was included. For controlled wall-clock comparisons, use `--workers 1`. All learners use one computational thread per job. Timing covers preparation, tuning, and final fitting, followed by a separate prediction time. Import time and any one-time LLM prior generation cost are outside these measurements.

> **Layout note.** This package moved from `phase42/` to `experiments/phase42/` after the final run. `PREREGISTRATION.md` and the final run's manifest keep the original paths and commands (`python -B -m phase42.run`). To verify the final run against its manifest, check out the `phase42-final` tag, which holds the exact code that produced it.

## Control revisions after the first complete run

The run in `phase42_results_20261224_134933` used the two earlier controls below. Rerun into a new directory to get the revised results.

- **Block-restricted shuffles.** The 36 shared macro features in `high_dim_51` are the same for every ETF on each date, and the cached prior scores all of them at 0.0. A full permutation therefore gave most per-ETF features a 0.0 score, which made the null easy to beat. Shuffled priors now permute within the per-ETF block and within the shared block separately (`experiments.phase42.models.block_shuffled`). Shared columns are found from the data (`shared_columns`), not from their names. For `core_9`, which has no shared columns, the shuffles match the Phase 4.1 shuffles exactly.
- **Wider Ridge grid.** The Phase 4.1 grid stopped at α = 1e5, and that top value won in 7–10 of 27 `core_9` folds. Every Ridge fit in Phase 4.2 now uses `logspace(7, -1, 17)`: fixed, baseline, stack candidates, screens and the forward protocol. The Lasso and ElasticNet grids and the short-sample fallbacks are unchanged. Fold logs record `grid_edge` (+1 strongest penalty, −1 weakest), and `summary.csv` reports `upper_edge_folds` and `lower_edge_folds`. A Ridge fit at α = 1e7 is close to the null forecast in size, but its ranking approaches the direction given by each feature's correlation with returns, so widening the grid further would not change positions.
- Phase 4.1 code is unchanged, so its fit manifests still verify. Phase 4.2 keeps its own copy of `tuned` instead. Any earlier forward freeze manifest no longer matches and must be recreated.

## Final design (preregistered)

The final run follows `PREREGISTRATION.md`, committed before the run. It names two primary hypotheses, a positive control and everything else as exploratory. Changes since `phase42_results_v2`:

- **Cross-sectional target.** `--target demeaned` trains every model on each ETF's excess return minus that day's cross-sectional mean, and scores MSE on day-demeaned forecasts. This matches the loss to the dollar-neutral portfolio, which never trades the common daily level. `--target raw` reproduces the earlier runs. Rank IC and realized P&L are computed the same way under both targets.
- **Block-restricted inverted priors.** Inverted priors reverse scores within the per-ETF block and within the shared-macro block (`block_inverted`). For `core_9` this matches Phase 4.1 inversion exactly.
- **Fair screens.** The LLM, correlation and random screens all keep 8 features drawn from the 15 per-ETF features. A 15-feature budget made every random screen identical to the LLM screen. There are now 49 random screens, and `shuffle_tests.csv` includes an LLM-versus-random-screen permutation test.
- **Positive control.** A planted feature with correlation 0.03 or 0.10 to the cross-sectional target is added to `high_dim_51`. It gets a correct (0.9), uniform or misleading (0.0) prior. `comparisons.csv` rows labeled `positive_control` show whether the design can detect a benefit when a prior really is informative. The planted feature uses each row's own future label by construction; it is an oracle for validation only.

## Experimental controls

| Question | Comparison |
|---|---|
| Robustness and safeguard | Single Lasso and Ridge at temperature 1 compare real, uniform, inverted, and 49 shuffled priors. All use the same dates and purged tuning. Compare the real-prior stack with the same stack after removing its two temperature-zero candidates. The high-dimensional fixed Ridge lookback sweep repeats 63, 126, 252, and 504 sessions. Its uniform variant is ordinary Ridge. |
| Shock performance and refit speed | Fit the real and uniform stacks every 21 or 63 sessions. Use the same dates and frozen priors. Compare the mean daily return benefit of faster refits in each configured event, in all events, outside events as the reference, and in events excluding 2022. Paired resampling uses the full calendar with event labels and keeps the gaps between events. Individual events under 120 sessions remain descriptive. |
| High-dimensional efficiency | Count final standardized coefficients at three thresholds, log selected-feature absolute correlation on training data, and record wall-clock time. Add 15 fixed near-duplicates and compare the real-versus-uniform difference in MSE deterioration. Compare LLM top-15 screening with a training-only correlation screen, ten equal-budget random screens, and full Ridge. The data-driven screen is repeated inside each validation fold. Every screen and the full-feature Ridge control use ordinary unit penalties. Historical screening outputs produced before this fix used prior-weighted penalties and differ from the corrected results. |

Outputs include `summary.csv`, `comparisons.csv`, `shuffle_tests.csv`, `shock_tests.csv`, `redundancy_interaction.csv`, `fold_diagnostics.csv`, and dated forecasts, returns, losses, and fold logs for each run. Pairwise bootstrap intervals are pointwise. Benjamini–Yekutieli corrections are reported for paired HAC p-values within each feature set and for the four shuffle tests per metric. The average shuffled result describes individual fits. An LLM score vector with 49 random permutations gives a minimum one-sided Monte Carlo p-value of 0.02 before adjustment.

The shorter refit cadence makes coefficients update sooner. It leaves the semantic scores frozen. The event test estimates historical outcomes and a calendar-based return interaction. The limited number of independent shocks constrains inference about future shocks.

## Prospective protocol

```bash
python -B -m experiments.phase42.forward --freeze --manifest ../Phase42_Calendar_Freeze.json
python -B -m experiments.phase42.forward --manifest ../Phase42_Calendar_Freeze.json --extended-prices data/prices_extended.parquet --through YYYY-MM-DD --out ../phase42_forward
```

Publish or otherwise independently timestamp the manifest before the evaluation data arrive. The manifest records the UTC freeze date, verifies the code, config, prior and prompt hashes, and fixes a real-versus-uniform Ridge comparison at temperature 1. It records that historical prior generation is unverified. Evaluation starts strictly after the freeze date, requires an exact prefix match to the frozen price history, and only scores settled five-session targets. Forward training incorporates newly available history through the same embargo. The forward runner checks that every row after the frozen reference follows the New York Stock Exchange (XNYS) calendar. It rejects missing sessions, holidays in the price rows, and prices past the declared coverage date. Replace `YYYY-MM-DD` with the last completed trading session you expect the file to cover. Omitting `--through` checks continuity through the last supplied row. The manifest records the exchange calendar package version. Create a new freeze after installing the calendar fix, since the original Phase 4.2 manifest refers to the prior code. Publish or independently timestamp the new manifest before collecting its evaluation data.
