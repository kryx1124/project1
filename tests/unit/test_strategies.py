from __future__ import annotations

import numpy as np
import pandas as pd

from tests.conftest import make_bars
from tradeplat.core import registry
from tradeplat.core.clock import sessions
from tradeplat.core.interfaces import DataView


def view(bars, i=-1, weights=None):
    idx = next(iter(bars.values())).index
    return DataView(bars, idx[i], weights, sessions(idx[0], idx[-1] + pd.Timedelta(days=40)))


def test_ma_crossover_long_only_in_uptrend():
    up = make_bars(np.linspace(100, 200, 260))
    down = make_bars(np.linspace(200, 100, 260))
    s = registry.create("strategy", "ma_crossover", universe=["UP", "DN"])
    w = s.target_weights(view({"UP": up, "DN": down}))
    assert w == {"UP": 0.5}


def test_ma_crossover_skips_short_history():
    s = registry.create("strategy", "ma_crossover", universe=["A"])
    assert s.target_weights(view({"A": make_bars(range(1, 100))})) == {}


def test_rsi2_enters_on_pullback_in_uptrend_and_exits():
    closes = list(np.linspace(100, 200, 250)) + [195, 190]  # sharp 2-day dip in an uptrend
    bars = {"SPY": make_bars(closes)}
    s = registry.create("strategy", "rsi2_pullback", universe=["SPY"])
    assert s.target_weights(view(bars)) == {"SPY": 1.0}
    bars2 = {"SPY": make_bars(closes + [200, 205, 210])}
    assert s.target_weights(view(bars2)) == {}  # RSI back above 70 -> out


def test_rsi2_ignores_dips_in_downtrend():
    closes = list(np.linspace(200, 100, 250)) + [95, 90]
    s = registry.create("strategy", "rsi2_pullback", universe=["SPY"])
    assert s.target_weights(view({"SPY": make_bars(closes)})) == {}


def test_consecutive_down_days():
    s = registry.create("strategy", "consecutive_down_days", universe=["SPY"], n_down=3, max_hold=5)
    base = [100 + i for i in range(10)]
    assert s.target_weights(view({"SPY": make_bars(base + [108, 107, 106])})) == {"SPY": 1.0}
    assert s.target_weights(view({"SPY": make_bars(base + [108, 107, 106, 105])})) == {"SPY": 1.0}
    assert s.target_weights(view({"SPY": make_bars(base + [108, 107, 106, 107])})) == {}  # up day exits
    assert s.target_weights(view({"SPY": make_bars(base + [108, 107])})) == {}


def test_sixty_forty_rebalances_monthly_only():
    n = 70
    bars = {"SPY": make_bars([100] * n), "AGG": make_bars([50] * n)}
    s = registry.create("strategy", "sixty_forty")
    assert s.target_weights(view(bars, 5)) == {"SPY": 0.6, "AGG": 0.4}  # no holdings yet
    held = {"SPY": 0.6, "AGG": 0.4}
    idx = bars["SPY"].index
    mid = next(i for i in range(1, n) if idx[i].month == idx[i - 1].month)
    assert s.target_weights(view(bars, mid, held)) is None
    first = next(i for i in range(1, n) if idx[i].month != idx[i - 1].month)
    assert s.target_weights(view(bars, first, held)) == {"SPY": 0.6, "AGG": 0.4}


def test_faber_gtaa_holds_assets_above_sma():
    n = 300
    up, down = np.linspace(50, 100, n), np.linspace(100, 50, n)
    bars = {s: make_bars(up if s in ("VTI", "IEF") else down) for s in ("VTI", "EFA", "IEF", "VNQ", "DBC")}
    s = registry.create("strategy", "faber_gtaa")
    w = s.target_weights(view(bars))
    assert w == {"VTI": 0.2, "IEF": 0.2}


def test_buy_and_hold():
    bars = {"SPY": make_bars([100] * 30)}
    s = registry.create("strategy", "buy_and_hold")
    assert s.target_weights(view(bars, 3)) == {"SPY": 1.0}
