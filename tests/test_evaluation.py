import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from usdvnd.evaluation import (  # noqa: E402
    christoffersen_independence, diebold_mariano, kupiec_pof, pinball,
)
from usdvnd.risk import conformal_quantile  # noqa: E402


def test_kupiec_exact_rate_not_rejected():
    hits = np.array([1] * 5 + [0] * 95)
    lr, p = kupiec_pof(hits, 0.05)
    assert lr == pytest.approx(0, abs=1e-10)
    assert p == pytest.approx(1)


def test_kupiec_zero_hits_rejected_at_95():
    # 0 exceedances out of 100 when 5 are expected: LR = -2 * 100 * ln(0.95)
    lr, p = kupiec_pof(np.zeros(100), 0.05)
    assert lr == pytest.approx(-200 * np.log(0.95))
    assert p < 0.01


def test_christoffersen_detects_clustering():
    clustered = np.array([0] * 45 + [1] * 5 + [0] * 50)
    spread = np.array(([0] * 19 + [1]) * 5)
    assert christoffersen_independence(clustered)[1] < 0.01
    assert christoffersen_independence(spread)[1] > 0.05


def test_diebold_mariano_sign():
    rng = np.random.default_rng(0)
    a = rng.random(200)
    stat, p = diebold_mariano(a, a + 0.5)
    assert stat < 0 and p < 0.001


def test_pinball():
    assert pinball(10, 8, 0.9) == pytest.approx(1.8)
    assert pinball(8, 10, 0.9) == pytest.approx(0.2)


def test_conformal_quantile_finite_sample():
    scores = np.arange(1, 20)  # n = 19, (n + 1) * 0.95 = 19 -> largest score
    assert conformal_quantile(scores, 0.95) == 19


def test_reversal_spike_removes_only_bad_price():
    import pandas as pd
    from usdvnd.data import find_reversal_spikes

    idx = pd.bdate_range("2024-01-01", periods=6)
    # day 3 is a bad tick (-4% then back); day 5 is a real move that persists
    close = pd.Series([24000, 24010, 23050, 24020, 24500, 24510], index=idx, dtype=float)
    assert find_reversal_spikes(close) == [idx[2]]
