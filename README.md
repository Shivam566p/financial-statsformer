# Financial Statsformer

A stress test of Statsformer-style LLM feature priors on non-stationary financial time series. Statsformer turns an LLM's judgment of feature relevance into per-feature penalties for Lasso and Ridge, stacks the resulting models, and keeps prior-free models as a safeguard. This project asks whether that helps when forecasting 5-day cross-sectional returns for 15 liquid ETFs, under purged walk-forward validation with realistic trading costs.

## Research questions

1. **Non-stationary robustness.** Do the frozen semantic priors and the prior-free safeguard hold up under purged walk-forward validation?
2. **Macro-shock adaptation.** Does the model adapt to sudden, short-lived macro shocks?
3. **High-dimensional efficiency.** Do LLM priors reduce redundancy, prevent overfitting and save computation compared with standard tabular models?

Supporting questions: performance after costs against Ridge, Elastic Net and LightGBM; LLM rankings against uniform, shuffled and inverted rankings; and how much of any gain comes from the ranking, the stacking or the safeguard.

## Results

**Bottom line: the LLM feature priors gave no measurable benefit, and the test was able to detect one.** Neither preregistered hypothesis was supported. The positive control passed: when a prior really was informative, the same pipeline showed a large, significant gain. The null result therefore reflects the priors, not a lack of statistical power.

The final run followed the analysis plan in [`phase42/PREREGISTRATION.md`](phase42/PREREGISTRATION.md). The plan was committed and pushed (`a5bc192`) before the run started. All 296 jobs completed, with code and input fingerprints recorded in the run manifest. Out-of-sample decisions run from May 2020 to December 2026, about 1,650 trading days.

### Preregistered tests

| Test | Outcome |
|---|---|
| **H1. LLM ranking vs 49 block-shuffled rankings** (fixed Ridge, same tuning) | **Not supported.** Net Sharpe permutation p = 0.86 (9 features) and 0.48 (51 features). MSE p = 0.02 and 0.08 unadjusted, 0.29 and 0.59 after Benjamini–Yekutieli adjustment. |
| **H2. Statsformer stack with LLM priors vs uniform priors** | **Not supported.** ΔSharpe −0.10 (95% CI −0.30 to +0.09) with 9 features; 0.00 (−0.30 to +0.32) with 51 features. |
| **Positive control.** A planted feature with correlation 0.10 to the target | **Passed.** A correct prior beat a misleading one by ΔSharpe +0.64 (p < 0.001). The stack with a correct prior reached Sharpe 1.13, against 0.41 with uniform priors (p = 0.01). |

At the weaker planted correlation of 0.03, no prior effect was detectable. That gives a rough lower bound on the size of prior benefit this design can see.

### Performance after costs

Net Sharpe after 5 bps, preregistered cross-sectional target:

| | Stack, LLM priors | Stack, uniform priors | Ridge | Elastic Net | LightGBM |
|---|---|---|---|---|---|
| 9 per-ETF features | 0.21 | 0.31 | 0.06 | 0.14 | −0.13 |
| 51 features | 0.01 | 0.01 | −0.01 | −0.03 | −0.37 |

No Sharpe difference survives multiple-testing adjustment. With about 6.5 years of daily data, one Sharpe estimate has a standard error of roughly 0.39, so none of these values is distinguishable from zero either. The one robust model difference: with 51 features, the stack had lower forecast error than LightGBM (adjusted p = 0.014). Ridge and the uniform-prior stack also beat LightGBM, so this is a win for regularized linear models, not for the priors.

### Research questions

1. **Non-stationary robustness: no.** The LLM ranking did no better than uniform, block-shuffled or block-inverted rankings for either feature set. The prior-free safeguard had no measurable effect: ΔSharpe +0.01 with 9 features. With 51 features, removing it scored higher (0.28 vs 0.01), but the difference was not significant.
2. **Macro-shock adaptation: faster refitting hurts.** Refitting every 21 days instead of 63 lost about 5 bps a day more during event windows than in calm periods (9 features, LLM priors; 95% CI −9.1 to −1.1). The 2022 rate-hike year drives most of this. In exploratory tests, the stack beat Ridge during events by 5.2 bps a day (CI +0.5 to +10.4), but that came from the stacking, not the priors: LLM vs uniform priors during events was +0.5 bps a day (CI −0.9 to +1.9).
3. **High-dimensional efficiency: no gain.** An 8-feature LLM screen scored Sharpe 0.03, against an average of 0.08 for 49 random 8-feature screens (permutation p = 0.66). Adding 15 near-duplicate features hurt LLM and uniform priors equally (p = 0.35). The LLM priors made the 51-feature stack sparser (about 14 vs 19 nonzero coefficients), but fitting took about 2.6× longer (0.32 vs 0.12 seconds per fold) with no accuracy gain.

### Where any gains come from

Differences in net Sharpe:

| Source | 9 features | 51 features |
|---|---|---|
| LLM ranking (stack with LLM vs uniform priors) | −0.10 | 0.00 |
| Stacking vs a single prior-weighted Ridge | +0.18 | 0.00 |
| Stacking vs a single prior-weighted Lasso | +0.21 | −0.04 |
| Prior-free safeguard | +0.01 | −0.27 |

None of these is statistically significant. The positive control shows that the Statsformer machinery does exploit a prior that is truly informative; the LLM's rankings of these generic momentum, volatility and correlation features simply were not informative.

### Sensitivity analysis

The previous complete run used raw excess returns as the target instead of cross-sectional returns. It reached the same conclusion: no measurable prior benefit and no adjusted-significant Sharpe differences. Its Sharpe levels were higher (for example, stack with LLM priors 0.37 and 0.35), which shows how much the absolute Sharpe levels depend on design choices. Only the paired comparisons carry evidence.

| Net Sharpe after 5 bps, raw target | Stack, LLM priors | Stack, uniform priors | Ridge | Elastic Net | LightGBM |
|---|---|---|---|---|---|
| 9 per-ETF features | 0.37 | 0.33 | 0.25 | −0.14 | 0.29 |
| 51 features | 0.35 | 0.34 | 0.35 | −0.22 | −0.16 |

## Repository layout

| Path | Contents | Status |
|---|---|---|
| `phase42/` | Final experiments, summaries, preregistration and frozen forward-test protocol | **Current** |
| `phase41/` | Repaired benchmark: date-based purged splits, training-only scaling, complete trading accounting | Current foundation |
| `src/`, `scripts/` | Original pipeline. Feature construction (`src/features.py`) and prior handling (`src/priors.py`) are still used. | Superseded for evaluation |
| `results/` | Outputs of the original pipeline | Superseded; see [`results/README.md`](results/README.md) |
| `configs/` | Universe, dates, event windows and task descriptions | Current |
| `data/` | Frozen price snapshot (checksum-verified) and cached LLM priors with prompts | Current |

## Reproduce

```bash
python -m pip install -r phase42/requirements.txt
python -B -m unittest phase41.test_repairs phase42.test_experiments -v
python -B -m phase42.run --out ../phase42_results_final --workers 6 --require-lightgbm --target demeaned
```

The runner verifies the price checksum, refuses to reuse an output folder, and writes a manifest of code and input fingerprints. See [`phase42/README.md`](phase42/README.md) for the design and [`phase41/README.md`](phase41/README.md) for the repairs to the original pipeline.

## Design safeguards

- Features use only data through the previous close. Targets run from close *t* to close *t*+5.
- Training labels end at least 6 sessions before each test block. Inner tuning folds split by date with a 10-session purge gap.
- Every model shares the same dates, windows, tuning protocol, portfolio construction and 5 bps cost model.
- Paired block-bootstrap intervals, Newey–West tests and Benjamini–Yekutieli adjustment.
- A positive control checks that the design can detect a benefit when a prior really is informative.

## Limitations

- The LLM priors were generated after the test period, so historical tests are retrospective. `phase42/forward.py` freezes the protocol for a truly out-of-sample evaluation on future data.
- In the 51-feature set, 36 macro features take the same value for every ETF on a date, so they cannot change the cross-sectional ranking in a pooled linear model.
- Event windows were chosen with hindsight, and only the 2022 window is long enough for inference.
- No spread, market-impact or borrowing-cost model beyond the 5 bps charge.
