"""Can we forecast the price itself? Rolling 1-day comparison against 'tomorrow = today'."""
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA


def rolling_price_forecasts(close, n_test=100, order=(1, 1, 1)):
    """1-day-ahead price forecasts for the last n_test days.

    naive: P_t = P_{t-1}
    drift: naive plus the average past daily change
    arima: ARIMA(order) refitted every day on data before t
    """
    start = len(close) - n_test
    rows = []
    for t in range(start, len(close)):
        train = close.iloc[:t].to_numpy()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            arima_fc = ARIMA(train, order=order).fit().forecast(1)[0]
        rows.append({
            "date": close.index[t],
            "actual": close.iloc[t],
            "naive": train[-1],
            "drift": train[-1] + np.mean(np.diff(train)),
            "arima": arima_fc,
        })
    return pd.DataFrame(rows).set_index("date")
