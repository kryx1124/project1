"""Plain data types shared by every module. No behaviour lives here."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum

import pandas as pd

# Daily bars for one symbol: DataFrame indexed by session date (tz-naive midnight
# Timestamp of the New York trading day), columns open/high/low/close/volume,
# prices split- and dividend-adjusted. A daily bar is known at that day's close.
BarFrame = pd.DataFrame
BAR_COLUMNS = ["open", "high", "low", "close", "volume"]

# Strategy output: symbol -> fraction of the strategy's capital (0.25 = 25%).
TargetWeights = dict[str, float]


class Side(StrEnum):
    BUY = "buy"
    SELL = "sell"


class Mode(StrEnum):
    BACKTEST = "backtest"
    PAPER = "paper"
    LIVE = "live"


class Horizon(StrEnum):
    INTRADAY = "I"
    SWING = "S"
    POSITION = "P"


@dataclass(frozen=True)
class StrategyMeta:
    """What a strategy is and what it needs. Used by the data-needs matrix and reports."""

    id: str  # library number, e.g. "12" or "O19"
    title: str
    family: str  # trend | mean_reversion | stat_arb | factor | event | macro | options | ml | original | benchmark
    horizon: Horizon
    universe: tuple[str, ...]
    datasets: tuple[str, ...] = ("equity_daily",)
    asset_class: str = "equity"  # equity | option
    bar: str = "1D"


@dataclass(frozen=True)
class Order:
    symbol: str
    side: Side
    qty: float
    client_order_id: str
    reason: str = ""
    created_at: datetime | None = None
    order_type: str = "market"

    def with_qty(self, qty: float, reason: str) -> Order:
        return Order(
            symbol=self.symbol,
            side=self.side,
            qty=qty,
            client_order_id=self.client_order_id,
            reason=f"{self.reason}; {reason}" if self.reason else reason,
            created_at=self.created_at,
            order_type=self.order_type,
        )


@dataclass(frozen=True)
class Fill:
    client_order_id: str
    symbol: str
    side: Side
    qty: float
    price: float
    commission: float
    filled_at: datetime
    reason: str = ""


@dataclass
class Position:
    symbol: str
    qty: float
    avg_price: float


@dataclass
class Account:
    cash: float
    positions: dict[str, Position] = field(default_factory=dict)

    def market_value(self, prices: dict[str, float]) -> float:
        return sum(p.qty * prices.get(s, p.avg_price) for s, p in self.positions.items())

    def equity(self, prices: dict[str, float]) -> float:
        return self.cash + self.market_value(prices)

    def weights(self, prices: dict[str, float]) -> dict[str, float]:
        eq = self.equity(prices)
        if eq <= 0:
            return {}
        return {s: p.qty * prices.get(s, p.avg_price) / eq for s, p in self.positions.items()}


class Verdict(StrEnum):
    APPROVE = "approve"
    RESIZE = "resize"
    REJECT = "reject"


@dataclass(frozen=True)
class RiskDecision:
    verdict: Verdict
    rule: str
    reason: str = ""
    new_qty: float | None = None

    @staticmethod
    def approve(rule: str) -> RiskDecision:
        return RiskDecision(Verdict.APPROVE, rule)

    @staticmethod
    def reject(rule: str, reason: str) -> RiskDecision:
        return RiskDecision(Verdict.REJECT, rule, reason)

    @staticmethod
    def resize(rule: str, new_qty: float, reason: str) -> RiskDecision:
        return RiskDecision(Verdict.RESIZE, rule, reason, new_qty)
