"""#19 N consecutive down days on index ETFs.

Buy after ``n_down`` consecutive lower closes; exit on the first up close or
after ``max_hold`` sessions.
"""

from __future__ import annotations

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
            c = data.close(s, n + max_hold + 2)
            down = (c.diff() < 0).astype(int)
            run = down.groupby((down == 0).cumsum()).cumsum()  # length of current down streak
            # Days since the most recent entry signal (streak hit n), within max_hold.
            signal_days = [i for i in range(len(c)) if run.iloc[i] >= n]
            if not signal_days:
                continue
            last_sig = signal_days[-1]
            held_for = len(c) - 1 - last_sig
            if held_for == 0:
                out[s] = slice_
                continue
            after = c.iloc[last_sig:]
            up_since = bool((after.diff().iloc[1:] > 0).any())
            if not up_since and held_for < max_hold:
                out[s] = slice_
        return out
