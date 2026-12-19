"""#12 RSI(2) pullback above the 200-day MA (Connors-style) on SPY and QQQ.

Buy when close > SMA(200) and RSI(2) < entry; sell when RSI(2) > exit or the
close drops below SMA(200). The in/out state is recomputed from data each day,
so restarts can't desync it.
"""

from __future__ import annotations

import numpy as np

from tradeplat.core.interfaces import DataView, Strategy
from tradeplat.core.models import Horizon, StrategyMeta, TargetWeights
from tradeplat.core.registry import register_strategy
from tradeplat.strategies.indicators import hold_state_np, rsi_np, sma_np


@register_strategy("rsi2_pullback")
class RSI2Pullback(Strategy):
    meta = StrategyMeta(
        id="12",
        title="RSI(2) pullback above 200-day MA",
        family="mean_reversion",
        horizon=Horizon.SWING,
        universe=("SPY", "QQQ"),
    )
    defaults = {"rsi_len": 2, "entry": 10.0, "exit": 70.0, "trend_ma": 200, "state_lookback": 120}
    param_grid = {"entry": [5.0, 10.0, 15.0], "exit": [60.0, 70.0, 80.0]}
    cross_markets = [["EFA"], ["EEM"], ["IWM", "DIA"]]

    @property
    def warmup_bars(self) -> int:
        return int(self.params["trend_ma"]) + 5

    def target_weights(self, data: DataView) -> TargetWeights | None:
        p = self.params
        ma = int(p["trend_ma"])
        look = int(p["state_lookback"])
        slice_ = 1.0 / len(self.universe)
        out = {}
        for s in self.universe:
            if not data.has(s, self.warmup_bars):
                continue
            c = data.close_array(s, ma + look)
            trend = sma_np(c, ma)[-look:]
            n = int(p["rsi_len"])
            # Wilder smoothing forgets old data geometrically; 20*n extra bars is plenty.
            r = rsi_np(c[-(look + 20 * n) :], n)[-look:]
            cc = c[-look:]
            with np.errstate(invalid="ignore"):
                entries = (cc > trend) & (r < p["entry"])
                exits = (r > p["exit"]) | (cc < trend)
            if hold_state_np(entries, exits)[-1] > 0:
                out[s] = slice_
        return out
