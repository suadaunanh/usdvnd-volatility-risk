"""Load and clean daily USD/VND prices (Investing.com export)."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_FILE = ROOT / "data" / "raw" / "USDH.csv"

_COLUMNS = ["date", "close", "open", "high", "low", "volume", "change"]


def load_raw(path=RAW_FILE):
    """Read the raw CSV, parse dates and '25,480'-style numbers, sort by date."""
    df = pd.read_csv(path, encoding="utf-8-sig")
    df.columns = _COLUMNS
    df["date"] = pd.to_datetime(df["date"], format="%d/%m/%Y")
    for col in ["close", "open", "high", "low"]:
        df[col] = df[col].astype(str).str.replace(",", "", regex=False).astype(float)
    return df.drop(columns=["volume", "change"]).sort_values("date").reset_index(drop=True)


def drop_holidays(df):
    """Drop days when the market was closed.

    On holidays the export repeats the previous price with high == low.
    Keeping them would add fake zero returns and make volatility look lower.
    """
    return df[df["high"] != df["low"]].reset_index(drop=True)


def load_prices(path=RAW_FILE):
    """Cleaned trading-day prices indexed by date."""
    return drop_holidays(load_raw(path)).set_index("date")


def log_returns(close):
    """Daily log returns in percent: 100 * ln(P_t / P_{t-1})."""
    return (100 * np.log(close).diff()).dropna().rename("ret")
