"""Load and clean daily USD/VND prices (Investing.com exports)."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
DEFAULT_FILES = [RAW_DIR / "USDH.csv"]

_COLUMNS = ["date", "close", "open", "high", "low", "volume", "change"]


def _read_one(path):
    """Read one Investing.com export (Vietnamese or English headers, any quoting).

    Columns are taken by position: date, close, open, high, low, volume, change.
    Numbers use ',' as the thousands separator: '25,480' or '26,306.0'.
    """
    df = pd.read_csv(path, encoding="utf-8-sig", dtype=str)
    df = df.iloc[:, :len(_COLUMNS)]
    df.columns = _COLUMNS
    df["date"] = pd.to_datetime(df["date"], format="%d/%m/%Y")
    for col in ["close", "open", "high", "low"]:
        df[col] = df[col].astype(str).str.replace(",", "", regex=False).astype(float)
    return df[["date", "close", "open", "high", "low"]]


def load_raw(paths=None):
    """Read one or more exports, combine them, drop overlapping dates, sort by date."""
    paths = DEFAULT_FILES if paths is None else [Path(p) for p in paths]
    df = pd.concat([_read_one(p) for p in paths], ignore_index=True)
    df = df.drop_duplicates(subset="date", keep="last")
    return df.sort_values("date").reset_index(drop=True)


def drop_holidays(df):
    """Drop days when the market was closed.

    On holidays the export repeats the previous price with high == low.
    Keeping them would add fake zero returns and make volatility look lower.
    """
    return df[df["high"] != df["low"]].reset_index(drop=True)


def load_prices(paths=None):
    """Cleaned trading-day prices indexed by date."""
    return drop_holidays(load_raw(paths)).set_index("date")


# ---------------------------------------------------------------- fxconverter (close only)
FXCONVERTER_FILE = RAW_DIR / "usd_vnd_fxconverter_2018-01-01_2026-12-14.csv"


def find_reversal_spikes(close, min_move=0.7, max_net=0.3):
    """Dates of single-day bad prices: a jump of at least min_move % that the
    next day reverses, leaving less than max_net of the jump.

    Removing the bad price (not the two returns) joins the days on each side,
    so a real move that persists is never removed.
    """
    r = 100 * np.log(close).diff()
    nxt = r.shift(-1)
    bad = (r.abs() >= min_move) & (nxt.abs() >= min_move) & ((r + nxt).abs() < max_net * r.abs())
    return list(close.index[bad.to_numpy()])


def load_fxconverter(path=FXCONVERTER_FILE, start="2022-01-01"):
    """Close-only USD/VND series from fxconverter, cleaned.

    Steps (each one is counted in the returned report):
    1. keep dates from `start` (2019-2021 has ~40% unchanged days: stale prices)
    2. drop Saturdays and Sundays
    3. drop Vietnamese public holidays (no high/low to detect them otherwise)
    4. drop single-day price spikes that reverse the next day, until none remain
    """
    import holidays

    df = pd.read_csv(path)
    df.columns = ["date", "close"]
    df["date"] = pd.to_datetime(df["date"])
    close = df.set_index("date")["close"].sort_index()
    report = {"rows_in_file": len(close)}

    close = close[close.index >= start]
    report["rows_from_start"] = len(close)

    weekend = close.index.dayofweek >= 5
    report["weekend_rows_dropped"] = int(weekend.sum())
    close = close[~weekend]

    vn = holidays.country_holidays("VN", years=range(close.index[0].year, close.index[-1].year + 1))
    hol = close.index.isin(pd.to_datetime(list(vn.keys())))
    report["holidays_dropped"] = int(hol.sum())
    close = close[~hol]

    spikes = []
    while True:
        found = find_reversal_spikes(close)
        if not found:
            break
        spikes += found
        close = close.drop(found)
    report["spike_dates_dropped"] = [d.strftime("%Y-%m-%d") for d in sorted(spikes)]
    report["trading_days"] = len(close)
    return close.rename("close"), report


def log_returns(close):
    """Daily log returns in percent: 100 * ln(P_t / P_{t-1})."""
    return (100 * np.log(close).diff()).dropna().rename("ret")
