# USD/VND: forecasting volatility and risk instead of the rate

My thesis tried to forecast the USD/VND rate with ARIMA. The result: no model beat "tomorrow = today". This project takes the next step. The **direction** of the rate is close to random, but the **size** of daily moves is predictable. So I forecast volatility and use it to set 1-day Value-at-Risk limits and prediction intervals that are much tighter than fixed ones while keeping correct coverage.

Data: daily USD/VND from Investing.com, 2025-01-01 to 2025-12-12. After dropping 12 market holidays: 237 trading days, 236 log returns. All models are evaluated on the **last 100 days, rolling**: each day, every model is refit using only data before that day, then forecasts that day.

## Key results

| | Finding | Evidence |
|---|---|---|
| 1 | Direction is not predictable | ARIMA(1,1,1) does not beat the naive forecast (RMSE 22.7 vs 22.8 VND, Diebold-Mariano p = 0.82). Ljung-Box on volatility-standardized returns: p = 0.22 (lag 5), 0.09 (lag 10) |
| 2 | Size of moves is predictable | Ljung-Box on squared returns p < 0.001; ARCH-LM p < 0.001; excess kurtosis 9.3 |
| 3 | Volatility models beat constant variance | MSE down 76-81%, QLIKE better, DM p < 0.001 for EWMA, GARCH-normal and GARCH-t |
| 4 | GARCH does not beat EWMA | DM p = 0.20-0.49. Estimated α + β ≈ 1.00 (integrated GARCH), which is essentially EWMA |
| 5 | Volatility-aware VaR passes backtests; fixed limits do not | 95% VaR: constant-variance limit had 0 exceedances vs 5 expected (Kupiec p = 0.001) and was ~2.3x the EWMA limit. EWMA and GARCH-t pass Kupiec and Christoffersen for long and short USD at 95% and 99% |
| 6 | Tighter price intervals with correct coverage | 95% interval: GARCH-t 113 VND wide vs 204 VND constant (45% narrower), 97% coverage, pinball loss 43% lower |

![VaR backtest](results/figures/var_95_long_usd.png)
![Prediction intervals](results/figures/price_intervals_95.png)

### VaR backtest detail (95%, 100 days, 5 exceedances expected)

| Model | Long USD: exceedances | Short USD: exceedances | Passes all tests (both sides) |
|---|---|---|---|
| Constant variance | 0 | 0 | No (too conservative) |
| Historical simulation | 1 | 0 | No (too conservative) |
| EWMA (λ = 0.94) | 4 | 5 | Yes |
| GARCH(1,1) normal | 0 | 4 | No (long side too conservative) |
| GARCH(1,1) Student-t | 2 | 4 | Yes |

At 99% every model passes, but with 1 expected exceedance in 100 days the test has little power.

### Prediction intervals (next-day rate)

| Model | 80% width (VND) | 80% coverage | 95% width (VND) | 95% coverage |
|---|---|---|---|---|
| Constant variance | 133 | 98% | 204 | 100% |
| EWMA | 59 | 83% | 90 | 94% |
| GARCH-t | 60 | 88% | 113 | 97% |
| Conformal (raw) | 89 | 95% | 233 | 100% |
| Conformal + EWMA scaling | 43 | **73%** | 101 | 94% |

Conformal with EWMA scaling gives the narrowest 80% interval but under-covers. Its guarantee assumes the test period looks like the calibration period. The second half of 2025 was calmer than the first, so the scaled errors changed.

Full tables: [results/](results/).

## Robustness check: 2022-2026, 500 test days

One year is short, so I re-ran everything on a longer series: daily closes from 2022-01-04 to 2026-12-14 (1,229 trading days), with the **last 500 days** (from 2024-12-09) as the rolling test window. At 99%, VaR now expects 5 exceedances instead of 1, so the backtests have real power.

This series comes from a different source (fxconverter, close only, no high/low) and needed more cleaning, all logged in [00_data_cleaning.json](results/robustness_2022_2026/00_data_cleaning.json):

- Start in 2022: in 2019-2021, ~40% of days show an unchanged price (stale quotes) vs ~5% in the Investing.com data.
- Drop 114 weekend rows and 56 Vietnamese public holidays (`holidays` package).
- Drop 5 single-day bad prices: moves of 0.7% or more that fully reverse the next day (e.g. 2024-05-14: -4.0% then +4.0%). Only the bad price is removed, so real moves that persist are kept.

| | 2025, 100 test days | 2022-2026, 500 test days |
|---|---|---|
| ARIMA vs naive price forecast | no better (DM p = 0.82) | no better, slightly worse (DM p = 0.08) |
| Volatility models vs constant (QLIKE) | all better, p < 0.001 | GARCH better, p < 0.001; EWMA not significant (p = 0.09) |
| GARCH vs EWMA (QLIKE) | no difference (p = 0.20-0.49) | **GARCH better** (p = 0.005 normal, 0.012 Student-t) |
| GARCH α + β | ≈ 1.00 | 0.98 (normal), ≈ 1.00 (Student-t) |
| Student-t degrees of freedom | 3.4 | 2.9 |
| Models passing all VaR backtests (95% and 99%, long and short) | EWMA, GARCH-t | **GARCH-t only** |
| 95% interval: GARCH-t vs constant | 113 vs 204 VND, 97% coverage | 161 vs 198 VND (19% narrower), 94.6% coverage |

What holds and what changes:

- **Holds**: the rate is not forecastable (ARIMA never beats naive); volatility is (QLIKE strongly favours GARCH over constant variance); Student-t GARCH gives the most reliable VaR.
- **Changes**: with 5 years of data, GARCH has enough information to beat EWMA, which is consistent with the explanation that the 1-year sample was too short for it. EWMA fails at 99% (12 exceedances vs 5 expected on the long side): normal tails are too thin. Historical simulation gets the rate right but its exceedances cluster (Christoffersen p = 0.003), the textbook weakness of a fixed window. The interval gains are smaller (19% narrower rather than 45%), because the 2025 test window happened to be calmer than the year it was calibrated on.
- Under MSE no model beats constant variance significantly over 500 days. MSE on r² is dominated by a few large days, which is why QLIKE is the main loss.

## Methods

- **Cleaning**: drop days with high = low (market closed, price repeated). Keeping them adds fake zero returns and understates volatility.
- **Returns**: 100 × log(P_t / P_{t-1}), zero mean assumed.
- **Volatility models**: constant (expanding mean of r²), EWMA (RiskMetrics λ = 0.94), GARCH(1,1) with normal and Student-t errors (`arch`).
- **Losses**: MSE and QLIKE (Patton 2011) against the noisy proxy r²; Diebold-Mariano test with Harvey-Leybourne-Newbold correction.
- **VaR**: 1-day, 95% and 99%, long and short USD. Backtests: Kupiec (exceedance rate), Christoffersen independence (no clustering) and conditional coverage.
- **Intervals**: return quantiles mapped to price from the previous close; split-conformal with expanding calibration; pinball loss.

## Limitations

- The main sample is one year. The robustness check uses five years, but from a close-only source that needed spike and holiday cleaning.
- USD/VND is a managed rate (SBV central rate with a ±5% band); no macro or policy variables are used.
- Results on raw-return autocorrelation depend on the lag chosen (Ljung-Box lag 10 p = 0.02), which is why the claim about direction rests on the out-of-sample price test.

Next steps: a clean multi-year series with high/low, range-based volatility (Parkinson, using high/low), SBV central rate and interest-rate differentials as inputs.

## Run it

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python run_all.py      # main result, about 10 seconds, writes results/
.venv/bin/python run_all.py --source fxconverter --n-test 500 \
    --out results/robustness_2022_2026   # robustness check, about 20 seconds
.venv/bin/python -m pytest tests
```

## Layout

```
data/raw/            Investing.com exports (2025) and fxconverter closes (2018-2026)
src/usdvnd/
  data.py            load, clean (holidays, weekends, bad ticks), log returns
  diagnostics.py     Ljung-Box, ARCH-LM, Jarque-Bera
  price.py           rolling naive / drift / ARIMA price forecasts
  volatility.py      EWMA, GARCH, rolling variance forecasts
  evaluation.py      MSE, QLIKE, pinball, Diebold-Mariano, Kupiec, Christoffersen
  risk.py            VaR backtest, conformal, price intervals
run_all.py           runs everything, writes tables and figures
tests/               unit tests for the statistical tests
thesis/luanvan.R     original thesis (ARIMA, R)
```
