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

## Methods

- **Cleaning**: drop days with high = low (market closed, price repeated). Keeping them adds fake zero returns and understates volatility.
- **Returns**: 100 × log(P_t / P_{t-1}), zero mean assumed.
- **Volatility models**: constant (expanding mean of r²), EWMA (RiskMetrics λ = 0.94), GARCH(1,1) with normal and Student-t errors (`arch`).
- **Losses**: MSE and QLIKE (Patton 2011) against the noisy proxy r²; Diebold-Mariano test with Harvey-Leybourne-Newbold correction.
- **VaR**: 1-day, 95% and 99%, long and short USD. Backtests: Kupiec (exceedance rate), Christoffersen independence (no clustering) and conditional coverage.
- **Intervals**: return quantiles mapped to price from the previous close; split-conformal with expanding calibration; pinball loss.

## Limitations

- One year of data. Backtests at 99% are weak and GARCH has little data to learn from.
- USD/VND is a managed rate (SBV central rate with a ±5% band); no macro or policy variables are used.
- Results on raw-return autocorrelation depend on the lag chosen (Ljung-Box lag 10 p = 0.02), which is why the claim about direction rests on the out-of-sample price test.

Next steps: multi-year data, range-based volatility (Parkinson, using high/low), SBV central rate and interest-rate differentials as inputs.

## Run it

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python run_all.py      # about 10 seconds, writes results/
.venv/bin/python -m pytest tests
```

## Layout

```
data/raw/            Investing.com exports
src/usdvnd/
  data.py            load, clean, log returns
  diagnostics.py     Ljung-Box, ARCH-LM, Jarque-Bera
  price.py           rolling naive / drift / ARIMA price forecasts
  volatility.py      EWMA, GARCH, rolling variance forecasts
  evaluation.py      MSE, QLIKE, pinball, Diebold-Mariano, Kupiec, Christoffersen
  risk.py            VaR backtest, conformal, price intervals
run_all.py           runs everything, writes tables and figures
tests/               unit tests for the statistical tests
thesis/luanvan.R     original thesis (ARIMA, R)
```
