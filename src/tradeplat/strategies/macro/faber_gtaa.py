"""#45 Faber GTAA: equal weight across asset classes, each held only while its
month-end close is above its 10-month SMA. Evaluated at the last session of each month.
"""

from __future__ import annotations

from tradeplat.core.interfaces import DataView, Strategy
from tradeplat.core.models import Horizon, StrategyMeta, TargetWeights
from tradeplat.core.registry import register_strategy
from tradeplat.strategies.indicators import month_end_closes


@register_strategy("faber_gtaa")
class FaberGTAA(Strategy):
    meta = StrategyMeta(
        id="45",
        title="Faber GTAA (10-month SMA)",
        family="macro",
        horizon=Horizon.POSITION,
        universe=("VTI", "EFA", "IEF", "VNQ", "DBC"),
    )
    defaults = {"months": 10}
    param_grid = {"months": [6, 8, 10, 12]}
    cross_markets = [["SPY", "EFA", "TLT", "VNQ", "GLD"]]

    @property
    def warmup_bars(self) -> int:
        return 23 * int(self.params["months"])

    def target_weights(self, data: DataView) -> TargetWeights | None:
        if not data.is_last_session_of_month() and data.current_weights:
            return None
        months = int(self.params["months"])
        slice_ = 1.0 / len(self.universe)  # assets without history yet stay in cash
        out = {}
        for s in self.universe:
            if not data.has(s):
                continue
            me = month_end_closes(data.close(s))
            if len(me) < months:
                continue
            if me.iloc[-1] > me.iloc[-months:].mean():
                out[s] = slice_
        return out
