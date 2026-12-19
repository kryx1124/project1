"""#44 60/40 stocks/bonds, rebalanced monthly. Also used as a benchmark."""

from __future__ import annotations

from tradeplat.core.interfaces import DataView, Strategy
from tradeplat.core.models import Horizon, StrategyMeta, TargetWeights
from tradeplat.core.registry import register_strategy


@register_strategy("sixty_forty")
class SixtyForty(Strategy):
    meta = StrategyMeta(
        id="44", title="60/40 benchmark", family="macro", horizon=Horizon.POSITION, universe=("SPY", "AGG")
    )
    defaults = {"stock_weight": 0.6}
    param_grid = {"stock_weight": [0.4, 0.5, 0.6, 0.7, 0.8]}
    cross_markets = [["EFA", "AGG"], ["QQQ", "TLT"]]

    def target_weights(self, data: DataView) -> TargetWeights | None:
        stock, bond = self.universe[0], self.universe[1]
        if not (data.has(stock) and data.has(bond)):
            return None
        if data.current_weights and not data.is_first_session_of_month():
            return None
        w = float(self.params["stock_weight"])
        return {stock: w, bond: 1.0 - w}
