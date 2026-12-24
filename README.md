# Financial Statsformer

A stress test of Statsformer-style LLM feature priors on non-stationary financial time series. Statsformer turns an LLM's judgment of feature relevance into per-feature penalties for Lasso and Ridge, stacks the resulting models, and keeps prior-free models as a safeguard. This project asks whether that helps when forecasting 5-day cross-sectional returns for 15 liquid ETFs, under purged walk-forward validation with realistic trading costs.

## Research questions

1. **Non-stationary robustness.** Do the frozen semantic priors and the prior-free safeguard hold up under purged walk-forward validation?
2. **Macro-shock adaptation.** Does the model adapt to sudden, short-lived macro shocks?
3. **High-dimensional efficiency.** Do LLM priors reduce redundancy, prevent overfitting and save computation compared with standard tabular models?

Supporting questions: performance after costs against Ridge, Elastic Net and LightGBM; LLM rankings against uniform, shuffled and inverted rankings; and how much of any gain comes from the ranking, the stacking or the safeguard.

## Current status

The final run follows a preregistered plan ([`phase42/PREREGISTRATION.md`](phase42/PREREGISTRATION.md)). Its results will be added here. Results from the previous complete run, which used a raw excess-return target, are a sensitivity analysis:

| Net Sharpe after 5 bps | Stack, LLM priors | Stack, uniform priors | Ridge | Elastic Net | LightGBM |
|---|---|---|---|---|---|
| 9 per-ETF features | 0.37 | 0.33 | 0.25 | −0.14 | 0.29 |
| 51 features | 0.35 | 0.34 | 0.35 | −0.22 | −0.16 |

In that run the LLM priors gave no measurable benefit. Real rankings did no better than block-shuffled or inverted ones, and no comparison survived multiple-testing adjustment. The stacking architecture was competitive, and regularized linear models had clearly lower forecast error than LightGBM with 51 features. With about 6.5 years of daily out-of-sample data, Sharpe differences below roughly 0.5 cannot be distinguished from noise.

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
