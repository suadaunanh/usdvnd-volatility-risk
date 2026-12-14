"""Loss functions, Diebold-Mariano test and VaR backtests."""
import numpy as np
from scipy import stats


# ---------------------------------------------------------------- losses
def mse_var(r2, h):
    """Squared error between the variance proxy r^2 and the forecast h."""
    return (r2 - h) ** 2


def qlike(r2, h):
    """QLIKE loss (Patton 2011): r^2/h + ln h.

    Ranks models correctly even with a noisy proxy like r^2, and punishes
    under-predicting risk more than over-predicting it.
    """
    return r2 / h + np.log(h)


def pinball(y, q, tau):
    """Pinball (quantile) loss of quantile forecast q at level tau."""
    diff = y - q
    return np.maximum(tau * diff, (tau - 1) * diff)


def diebold_mariano(loss_a, loss_b):
    """Two-sided Diebold-Mariano test for 1-step forecasts.

    Uses the Harvey-Leybourne-Newbold small-sample correction.
    Negative statistic: model A has lower loss.
    """
    d = np.asarray(loss_a) - np.asarray(loss_b)
    n = len(d)
    stat = d.mean() / np.sqrt(d.var(ddof=1) / n)
    stat *= np.sqrt((n - 1) / n)  # HLN correction with h = 1
    p = 2 * stats.t.sf(abs(stat), df=n - 1)
    return stat, p


# ---------------------------------------------------------------- VaR backtests
def _xlogy(x, y):
    return 0.0 if x == 0 else x * np.log(y)


def kupiec_pof(hits, alpha):
    """Kupiec proportion-of-failures test.

    hits: 0/1 array, 1 when the loss exceeded VaR. alpha: expected rate (0.05).
    """
    hits = np.asarray(hits, dtype=int)
    n, x = len(hits), hits.sum()
    pi = x / n
    ll_null = _xlogy(n - x, 1 - alpha) + _xlogy(x, alpha)
    ll_alt = _xlogy(n - x, 1 - pi) + _xlogy(x, pi)
    lr = -2 * (ll_null - ll_alt)
    return lr, stats.chi2.sf(lr, df=1)


def christoffersen_independence(hits):
    """Christoffersen test that exceedances do not cluster (first-order Markov)."""
    hits = np.asarray(hits, dtype=int)
    prev, curr = hits[:-1], hits[1:]
    n00 = np.sum((prev == 0) & (curr == 0))
    n01 = np.sum((prev == 0) & (curr == 1))
    n10 = np.sum((prev == 1) & (curr == 0))
    n11 = np.sum((prev == 1) & (curr == 1))
    pi0 = n01 / (n00 + n01) if n00 + n01 else 0.0
    pi1 = n11 / (n10 + n11) if n10 + n11 else 0.0
    pi = (n01 + n11) / (n00 + n01 + n10 + n11)
    ll_null = _xlogy(n00 + n10, 1 - pi) + _xlogy(n01 + n11, pi)
    ll_alt = (_xlogy(n00, 1 - pi0) + _xlogy(n01, pi0)
              + _xlogy(n10, 1 - pi1) + _xlogy(n11, pi1))
    lr = -2 * (ll_null - ll_alt)
    return lr, stats.chi2.sf(lr, df=1)


def christoffersen_conditional(hits, alpha):
    """Joint test of correct rate and independence (LR_uc + LR_ind, 2 df)."""
    lr_uc, _ = kupiec_pof(hits, alpha)
    lr_ind, _ = christoffersen_independence(hits)
    lr = lr_uc + lr_ind
    return lr, stats.chi2.sf(lr, df=2)
