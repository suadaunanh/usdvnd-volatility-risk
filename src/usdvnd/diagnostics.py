"""Tests on returns: is the direction predictable? Is the size of moves predictable?"""
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch

from .volatility import ewma_variance


def _lb_p(x, lag):
    return float(acorr_ljungbox(x, lags=[lag])["lb_pvalue"].iloc[0])


def return_diagnostics(ret, lags=(5, 10), arch_lags=5, burn_in=20):
    """Summary statistics and dependence tests for a return series.

    Ljung-Box on raw returns over-rejects when volatility clusters, so it is
    also run on returns divided by the EWMA volatility forecast.
    """
    z = (ret / np.sqrt(ewma_variance(ret))).iloc[burn_in:]
    _, arch_p, _, _ = het_arch(ret, nlags=arch_lags)
    _, jb_p = stats.jarque_bera(ret)
    rows = {
        "n_returns": len(ret),
        "mean_pct": ret.mean(),
        "std_pct": ret.std(),
        "skewness": stats.skew(ret),
        "excess_kurtosis": stats.kurtosis(ret),
    }
    for lag in lags:
        rows[f"ljung_box_returns_lag{lag}_p"] = _lb_p(ret, lag)
    for lag in lags:
        rows[f"ljung_box_standardized_returns_lag{lag}_p"] = _lb_p(z, lag)
    for lag in lags:
        rows[f"ljung_box_squared_returns_lag{lag}_p"] = _lb_p(ret**2, lag)
    rows[f"arch_lm_lag{arch_lags}_p"] = arch_p
    rows["jarque_bera_p"] = jb_p
    return pd.Series(rows, name="value")
