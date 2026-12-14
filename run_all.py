"""Run the whole analysis and write tables, figures and a summary to results/.

Usage:
    # main result: Investing.com 2025, last 100 days
    python run_all.py
    # robustness check: fxconverter 2022-2026 (close only), last 500 days
    python run_all.py --source fxconverter --n-test 500 --out results/robustness_2022_2026
"""
import json
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent / "src"))

from usdvnd.data import load_fxconverter, load_prices, load_raw, log_returns  # noqa: E402
from usdvnd.diagnostics import return_diagnostics  # noqa: E402
from usdvnd.evaluation import diebold_mariano, mse_var, qlike  # noqa: E402
from usdvnd.price import rolling_price_forecasts  # noqa: E402
from usdvnd.risk import price_intervals, var_backtest  # noqa: E402
from usdvnd.volatility import VOL_MODELS, ewma_variance, rolling_forecasts  # noqa: E402

ROOT = Path(__file__).parent
COLORS = {"constant": "#888888", "hist_sim": "#b07aa1", "ewma": "#4e79a7",
          "garch_n": "#59a14f", "garch_t": "#e15759"}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", choices=["investing", "fxconverter"], default="investing")
    parser.add_argument("--data", nargs="+", help="Investing.com CSV exports (combined, overlaps dropped)")
    parser.add_argument("--start", default="2022-01-01", help="first date kept (fxconverter only)")
    parser.add_argument("--n-test", type=int, default=100, help="number of rolling out-of-sample days")
    parser.add_argument("--out", default="results", help="output folder")
    return parser.parse_args()


def main():
    args = parse_args()
    n_test = args.n_test
    out = ROOT / args.out
    fig = out / "figures"
    fig.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.float_format", lambda x: f"{x:.4f}")

    # ---------------------------------------------------------------- data
    if args.source == "fxconverter":
        close, report = load_fxconverter(start=args.start)
    else:
        raw = load_raw(args.data)
        close = load_prices(args.data)["close"]
        report = {"rows_in_file": len(raw), "holidays_dropped": len(raw) - len(close),
                  "trading_days": len(close)}
    ret = log_returns(close)
    report.update(source=args.source, returns=len(ret), n_test=n_test,
                  first_date=f"{close.index[0]:%Y-%m-%d}", last_date=f"{close.index[-1]:%Y-%m-%d}",
                  test_start=f"{ret.index[-n_test]:%Y-%m-%d}")
    (out / "00_data_cleaning.json").write_text(json.dumps(report, indent=2))
    print("Data:", json.dumps(report, indent=2))

    # ---------------------------------------------------------------- 1. diagnostics
    diag = return_diagnostics(ret)
    diag.to_csv(out / "01_diagnostics.csv")
    print("\n1. Return diagnostics\n", diag)

    # ---------------------------------------------------------------- 2. price forecasts
    pf = rolling_price_forecasts(close, n_test)
    price_rows = []
    for m in ["naive", "drift", "arima"]:
        err = pf["actual"] - pf[m]
        row = {"model": m, "rmse_vnd": np.sqrt((err**2).mean()), "mae_vnd": err.abs().mean()}
        if m != "naive":
            _, row["dm_p_vs_naive"] = diebold_mariano(err**2, (pf["actual"] - pf["naive"]) ** 2)
        price_rows.append(row)
    price_tbl = pd.DataFrame(price_rows)
    price_tbl.to_csv(out / "02_price_forecasts.csv", index=False)
    print("\n2. Price forecasts (rolling 1-day)\n", price_tbl)

    # ---------------------------------------------------------------- 3. volatility
    fc, params = rolling_forecasts(ret, n_test)
    fc.to_csv(out / "rolling_forecasts.csv")
    params.to_csv(out / "garch_params.csv", index=False)
    r2 = fc["ret"] ** 2
    vol_rows = []
    for m in VOL_MODELS:
        h = fc[f"{m}_var"]
        row = {"model": m, "mse": mse_var(r2, h).mean(), "qlike": qlike(r2, h).mean()}
        if m != "constant":
            hc = fc["constant_var"]
            _, row["dm_mse_p_vs_constant"] = diebold_mariano(mse_var(r2, h), mse_var(r2, hc))
            _, row["dm_qlike_p_vs_constant"] = diebold_mariano(qlike(r2, h), qlike(r2, hc))
        if m.startswith("garch"):
            he = fc["ewma_var"]
            _, row["dm_mse_p_vs_ewma"] = diebold_mariano(mse_var(r2, h), mse_var(r2, he))
            _, row["dm_qlike_p_vs_ewma"] = diebold_mariano(qlike(r2, h), qlike(r2, he))
        vol_rows.append(row)
    vol_tbl = pd.DataFrame(vol_rows)
    base = vol_tbl.loc[vol_tbl.model == "constant", "mse"].iloc[0]
    vol_tbl["mse_reduction_vs_constant"] = 1 - vol_tbl["mse"] / base
    vol_tbl.to_csv(out / "03_volatility_forecasts.csv", index=False)
    print("\n3. Volatility forecasts\n", vol_tbl.T)
    param_summary = params.groupby("model")[["alpha", "beta", "persistence", "nu"]].median()
    param_summary.to_csv(out / "03b_garch_params_median.csv")
    print("\nGARCH parameters (median over refits)\n", param_summary)

    # ---------------------------------------------------------------- 4. VaR
    var_tbl, var_paths = var_backtest(fc, ret)
    var_tbl.to_csv(out / "04_var_backtest.csv", index=False)
    print("\n4. VaR backtests\n", var_tbl.to_string(index=False))

    # ---------------------------------------------------------------- 5. intervals
    ewma_all = ewma_variance(ret)
    int_tbl, int_paths = price_intervals(fc, ret, close, ewma_all)
    int_tbl.to_csv(out / "05_price_intervals.csv", index=False)
    print("\n5. Price intervals\n", int_tbl.to_string(index=False))

    # ---------------------------------------------------------------- figures
    plot_price(close, fig / "price.png")
    plot_returns(ret, fig / "returns.png")
    plot_volatility(fc, fig / "volatility_forecasts.png")
    plot_var(fc, var_paths, fig / "var_95_long_usd.png")
    plot_intervals(close, fc, int_paths, fig / "price_intervals_95.png")
    print(f"\nTables and figures written to {out}")


# ---------------------------------------------------------------- plots
def plot_price(close, path):
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(close.index, close, color="#4e79a7")
    y0, y1 = close.index[0].year, close.index[-1].year
    years = str(y0) if y0 == y1 else f"{y0}-{y1}"
    ax.set_title(f"USD/VND closing rate, {years} (trading days)")
    ax.set_ylabel("VND per USD")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_returns(ret, path):
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    axes[0].plot(ret.index, ret, color="#4e79a7", lw=0.8)
    axes[0].set_title("Daily log return (%): direction looks random")
    axes[1].plot(ret.index, ret**2, color="#e15759", lw=0.8)
    axes[1].set_title("Squared return: large moves cluster together")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_volatility(fc, path):
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(fc.index, fc["ret"].abs(), color="#cccccc", label="|return| (realised)")
    for m in VOL_MODELS:
        ax.plot(fc.index, np.sqrt(fc[f"{m}_var"]), color=COLORS[m], label=m, lw=1.5)
    ax.set_title("1-day volatility forecasts (%), rolling out of sample")
    ax.legend(frameon=False, ncol=5)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_var(fc, var_paths, path):
    fig, ax = plt.subplots(figsize=(10, 4))
    loss = -fc["ret"]
    ax.bar(fc.index, loss, color="#cccccc", label="daily loss, long USD (%)")
    for m in ["hist_sim", "ewma", "garch_t"]:
        v = var_paths[(0.95, "long_usd", m)]
        ax.plot(fc.index, v, color=COLORS[m], label=f"95% VaR {m}", lw=1.5)
        hit = loss > v
        ax.scatter(fc.index[hit], loss[hit], color=COLORS[m], zorder=3, s=20)
    ax.set_title("95% 1-day VaR for a long-USD position (dots = exceedances)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_intervals(close, fc, int_paths, path):
    fig, ax = plt.subplots(figsize=(10, 4))
    for m, alpha in [("constant", 0.15), ("garch_t", 0.35)]:
        lo, hi = int_paths[(0.95, m)]
        ax.fill_between(fc.index, lo, hi, color=COLORS[m], alpha=alpha, label=f"95% interval {m}")
    ax.plot(fc.index, close.loc[fc.index], color="black", lw=1, label="actual")
    ax.set_title("95% prediction interval for next-day rate (VND)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
