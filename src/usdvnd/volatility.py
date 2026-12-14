"""One-day-ahead variance forecasts, evaluated out of sample day by day.

For each day t in the test window, every model only sees returns before t.
"""
import warnings

import numpy as np
import pandas as pd
from arch import arch_model
from scipy import stats

EWMA_LAMBDA = 0.94  # RiskMetrics daily value


def ewma_variance(ret, lam=EWMA_LAMBDA, init_window=20):
    """sigma2_t = lam * sigma2_{t-1} + (1 - lam) * r_{t-1}^2 (uses data before t only)."""
    r = ret.to_numpy()
    s2 = np.empty(len(r))
    s2[0] = np.mean(r[:init_window] ** 2)
    for t in range(1, len(r)):
        s2[t] = lam * s2[t - 1] + (1 - lam) * r[t - 1] ** 2
    return pd.Series(s2, index=ret.index, name="ewma")


def _fit_garch(train, dist):
    model = arch_model(train, mean="Zero", vol="GARCH", p=1, q=1, dist=dist, rescale=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return model.fit(disp="off", show_warning=False)


def rolling_forecasts(ret, n_test=100):
    """Rolling 1-step forecasts for the last n_test returns.

    Returns a DataFrame indexed by test date with the realised return and,
    for each model, the forecast variance (columns ending in _var).
    Also returns GARCH parameter estimates for every refit.
    """
    ewma = ewma_variance(ret)
    start = len(ret) - n_test
    rows, params = [], []
    for t in range(start, len(ret)):
        train = ret.iloc[:t]
        row = {
            "date": ret.index[t],
            "ret": ret.iloc[t],
            "constant_var": np.mean(train.to_numpy() ** 2),
            "ewma_var": ewma.iloc[t],
        }
        for name, dist in [("garch_n", "normal"), ("garch_t", "t")]:
            res = _fit_garch(train, dist)
            row[f"{name}_var"] = float(res.forecast(horizon=1, reindex=False).variance.iloc[-1, 0])
            p = res.params
            params.append({
                "date": ret.index[t], "model": name, "omega": p["omega"],
                "alpha": p["alpha[1]"], "beta": p["beta[1]"],
                "persistence": p["alpha[1]"] + p["beta[1]"],
                "nu": p.get("nu", np.nan),
            })
            if dist == "t":
                row["garch_t_nu"] = p["nu"]
        rows.append(row)
    return pd.DataFrame(rows).set_index("date"), pd.DataFrame(params)


VOL_MODELS = ["constant", "ewma", "garch_n", "garch_t"]


def standardized_quantile(model, q, nu=None):
    """Quantile of the model's unit-variance shock distribution."""
    if model == "garch_t":
        return stats.t.ppf(q, nu) * np.sqrt((nu - 2) / nu)
    return stats.norm.ppf(q)
