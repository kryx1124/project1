"""Benchmark: equal-weight buy and hold (default SPY). Also the simplest strategy template."""

from __future__ import annotations

from tradeplat.core.interfaces import DataView, Strategy
from tradeplat.core.models import Horizon, StrategyMeta, TargetWeights
from tradeplat.core.registry import register_strategy


@register_strategy("buy_and_hold")
class BuyAndHold(Strategy):
    meta = StrategyMeta(id="B1", title="Buy and hold", family="benchmark", horizon=Horizon.POSITION, universe=("SPY",))
    defaults = {"rebalance": "monthly"}  # monthly | never

    def target_weights(self, data: DataView) -> TargetWeights | None:
        live = [s for s in self.universe if data.has(s)]
        if not live:
            return None
        held = set(data.current_weights)
        if held == set(live) and (self.params["rebalance"] == "never" or not data.is_first_session_of_month()):
            return None
        return {s: 1.0 / len(live) for s in live}
