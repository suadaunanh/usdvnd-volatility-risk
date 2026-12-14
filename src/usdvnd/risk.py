"""Value-at-Risk and prediction intervals built from the rolling forecasts."""
import numpy as np
import pandas as pd

from .evaluation import christoffersen_conditional, christoffersen_independence, kupiec_pof, pinball
from .volatility import VOL_MODELS, standardized_quantile


def _quantile_frame(fc, ret, q):
    """Return-quantile forecasts at level q for every model, one column each.

    Includes historical simulation (empirical quantile of all past returns),
    a common fixed-limit approach in practice.
    """
    out = {}
    for m in VOL_MODELS:
        z = standardized_quantile(m, q, fc.get("garch_t_nu"))
        out[m] = np.sqrt(fc[f"{m}_var"]) * z
    start = ret.index.get_loc(fc.index[0])
    out["hist_sim"] = [np.quantile(ret.iloc[:t], q) for t in range(start, start + len(fc))]
    return pd.DataFrame(out, index=fc.index)


# ---------------------------------------------------------------- VaR
def var_backtest(fc, ret, levels=(0.95, 0.99)):
    """Backtest 1-day VaR for long-USD (loss when USD falls) and short-USD positions."""
    rows, var_paths = [], {}
    for level in levels:
        alpha = 1 - level
        for side, q in [("long_usd", alpha), ("short_usd", 1 - alpha)]:
            qf = _quantile_frame(fc, ret, q)
            for m in qf.columns:
                if side == "long_usd":
                    var = -qf[m]                # loss threshold, positive number
                    hits = (fc["ret"] < -var).astype(int)
                else:
                    var = qf[m]
                    hits = (fc["ret"] > var).astype(int)
                var_paths[(level, side, m)] = var
                _, p_uc = kupiec_pof(hits, alpha)
                _, p_ind = christoffersen_independence(hits)
                _, p_cc = christoffersen_conditional(hits, alpha)
                rows.append({
                    "level": level, "side": side, "model": m,
                    "exceedances": int(hits.sum()), "expected": alpha * len(hits),
                    "avg_var_pct": var.mean(),
                    "kupiec_p": p_uc, "christoffersen_ind_p": p_ind, "christoffersen_cc_p": p_cc,
                    "passes_all_5pct": min(p_uc, p_ind, p_cc) > 0.05,
                })
    return pd.DataFrame(rows), var_paths


# ---------------------------------------------------------------- conformal
def conformal_quantile(scores, level):
    """Split-conformal quantile with the finite-sample (n + 1) correction."""
    n = len(scores)
    k = min(int(np.ceil((n + 1) * level)), n)
    return np.sort(scores)[k - 1]


def _conformal_halfwidths(fc, ret, ewma_all, level):
    """Half-widths (in % return) for two conformal methods.

    conformal_raw:  quantile of past |r|
    conformal_ewma: quantile of past |r / sigma_ewma|, scaled by today's sigma_ewma
    Calibration uses every return before the test day.
    """
    start = ret.index.get_loc(fc.index[0])
    raw, scaled = [], []
    z = (ret / np.sqrt(ewma_all)).abs()
    for t in range(start, start + len(fc)):
        raw.append(conformal_quantile(ret.iloc[:t].abs().to_numpy(), level))
        scaled.append(conformal_quantile(z.iloc[20:t].to_numpy(), level) * np.sqrt(ewma_all.iloc[t]))
    return pd.Series(raw, index=fc.index), pd.Series(scaled, index=fc.index)


# ---------------------------------------------------------------- intervals
def price_intervals(fc, ret, close, ewma_all, levels=(0.80, 0.95)):
    """Prediction intervals for tomorrow's price, from yesterday's close.

    Returns a summary table (width in VND, coverage, pinball loss) and the
    interval paths for plotting.
    """
    prev_close = close.shift(1).loc[fc.index]
    actual = close.loc[fc.index]
    rows, paths = [], {}
    for level in levels:
        lo_q, hi_q = (1 - level) / 2, 1 - (1 - level) / 2
        lo, hi = _quantile_frame(fc, ret, lo_q), _quantile_frame(fc, ret, hi_q)
        raw_hw, ewma_hw = _conformal_halfwidths(fc, ret, ewma_all, level)
        lo["conformal_raw"], hi["conformal_raw"] = -raw_hw, raw_hw
        lo["conformal_ewma"], hi["conformal_ewma"] = -ewma_hw, ewma_hw
        for m in lo.columns:
            p_lo = prev_close * np.exp(lo[m] / 100)
            p_hi = prev_close * np.exp(hi[m] / 100)
            covered = (actual >= p_lo) & (actual <= p_hi)
            loss = (pinball(actual, p_lo, lo_q) + pinball(actual, p_hi, hi_q)) / 2
            paths[(level, m)] = (p_lo, p_hi)
            rows.append({
                "level": level, "model": m,
                "avg_width_vnd": (p_hi - p_lo).mean(),
                "coverage": covered.mean(),
                "pinball_loss": loss.mean(),
            })
    return pd.DataFrame(rows), paths
