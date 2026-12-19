"""#19 N consecutive down days on index ETFs.

Buy after ``n_down`` consecutive lower closes; exit on the first up close or
after ``max_hold`` sessions.
"""

from __future__ import annotations

import numpy as np

from tradeplat.core.interfaces import DataView, Strategy
from tradeplat.core.models import Horizon, StrategyMeta, TargetWeights
from tradeplat.core.registry import register_strategy


@register_strategy("consecutive_down_days")
class ConsecutiveDownDays(Strategy):
    meta = StrategyMeta(
        id="19",
        title="N consecutive down days",
        family="mean_reversion",
        horizon=Horizon.SWING,
        universe=("SPY", "QQQ", "IWM", "DIA"),
    )
    defaults = {"n_down": 3, "max_hold": 5}
    param_grid = {"n_down": [2, 3, 4], "max_hold": [3, 5, 10]}
    cross_markets = [["EFA", "EEM"], ["XLK", "XLF", "XLE"]]

    @property
    def warmup_bars(self) -> int:
        return int(self.params["n_down"]) + int(self.params["max_hold"]) + 2

    def target_weights(self, data: DataView) -> TargetWeights | None:
        n, max_hold = int(self.params["n_down"]), int(self.params["max_hold"])
        slice_ = 1.0 / len(self.universe)
        out = {}
        for s in self.universe:
            if not data.has(s, self.warmup_bars):
                continue
            c = data.close_array(s, n + max_hold + 2)
            down = np.diff(c) < 0
            # streak[i] = consecutive down closes ending at close i+1
            streak = np.zeros(len(down), dtype=int)
            run = 0
            for i, d in enumerate(down):
                run = run + 1 if d else 0
                streak[i] = run
            hits = np.flatnonzero(streak >= n)
            if not len(hits):
                continue
            last_sig = hits[-1]
            held_for = len(down) - 1 - last_sig
            up_since = bool((~down[last_sig + 1 :]).any()) if held_for > 0 else False
            # An "up" day here means not down: a flat close also ends the trade.
            if held_for == 0 or (not up_since and held_for < max_hold):
                out[s] = slice_
        return out
