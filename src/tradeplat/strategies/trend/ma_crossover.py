"""#1 Moving-average crossover (50/200) on SPY, QQQ and sector ETFs.

Each ETF gets an equal slice of capital and is held while its fast SMA is above
its slow SMA, otherwise that slice sits in cash.
"""

from __future__ import annotations

from tradeplat.core.interfaces import DataView, Strategy
from tradeplat.core.models import Horizon, StrategyMeta, TargetWeights
from tradeplat.core.registry import register_strategy

SECTORS = ("XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY")


@register_strategy("ma_crossover")
class MACrossover(Strategy):
    meta = StrategyMeta(
        id="1", title="MA crossover 50/200", family="trend", horizon=Horizon.POSITION, universe=("SPY", "QQQ", *SECTORS)
    )
    defaults = {"fast": 50, "slow": 200}
    param_grid = {"fast": [20, 50, 100], "slow": [150, 200, 250]}
    cross_markets = [["EFA", "EEM"], ["IWM", "DIA"], ["TLT", "GLD"]]

    @property
    def warmup_bars(self) -> int:
        return int(self.params["slow"])

    def target_weights(self, data: DataView) -> TargetWeights | None:
        fast, slow = int(self.params["fast"]), int(self.params["slow"])
        live = [s for s in self.universe if data.has(s, slow)]
        if not live:
            return {}
        slice_ = 1.0 / len(live)
        out = {}
        for s in live:
            c = data.close_array(s, slow)
            if c[-fast:].mean() > c.mean():
                out[s] = slice_
        return out
