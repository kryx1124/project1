"""The plug-in interfaces. The engine only talks to these.

To add something new, subclass one of these in any module, decorate it with the
matching ``@register_*`` decorator from ``tradeplat.core.registry``, and refer
to it by name in YAML config.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from tradeplat.core.models import (
    BAR_COLUMNS,
    Account,
    BarFrame,
    Fill,
    Order,
    RiskDecision,
    StrategyMeta,
    TargetWeights,
)


# --------------------------------------------------------------------------- data
class DataProvider(ABC):
    """Supplies daily bars (or other series) for symbols. One provider can serve many datasets."""

    name: ClassVar[str] = "unnamed"
    #: True for sources that must never feed paper/live trading (e.g. yfinance).
    research_only: ClassVar[bool] = False

    def __init__(self, **params: Any) -> None:
        self.params = params

    @abstractmethod
    def daily_bars(self, symbols: Sequence[str], start: date, end: date) -> dict[str, BarFrame]:
        """Adjusted daily bars with session dates in [start, end] (inclusive)."""


class DataView:
    """Read-only, point-in-time window. Strategies only ever see this.

    Only bars with label <= ``asof`` are visible, where ``asof`` is the session
    whose close we are deciding at. Look-ahead is impossible by construction.
    """

    def __init__(
        self,
        bars: dict[str, BarFrame],
        asof: pd.Timestamp,
        current_weights: dict[str, float] | None = None,
        sessions: pd.DatetimeIndex | None = None,
    ) -> None:
        self._asof = pd.Timestamp(asof)
        self._bars: dict[str, BarFrame] = {}
        for s, df in bars.items():
            end = int(df.index.searchsorted(self._asof, side="right"))
            self._bars[s] = df.iloc[:end]
        self._weights = dict(current_weights or {})
        self._sessions = sessions

    # --- time -----------------------------------------------------------
    @property
    def asof(self) -> pd.Timestamp:
        return self._asof

    def is_first_session_of_month(self) -> bool:
        prev = self.previous_session()
        return prev is None or prev.month != self._asof.month

    def is_last_session_of_month(self) -> bool:
        nxt = self.next_session()
        return nxt is None or nxt.month != self._asof.month

    def previous_session(self) -> pd.Timestamp | None:
        if self._sessions is None:
            return None
        i = int(self._sessions.searchsorted(self._asof)) - 1
        return self._sessions[i] if i >= 0 else None

    def next_session(self) -> pd.Timestamp | None:
        """The calendar's next trading day. Knowing the calendar is not look-ahead."""
        if self._sessions is None:
            return None
        i = int(self._sessions.searchsorted(self._asof, side="right"))
        return self._sessions[i] if i < len(self._sessions) else None

    # --- data -----------------------------------------------------------
    @property
    def symbols(self) -> list[str]:
        return list(self._bars)

    def has(self, symbol: str, min_bars: int = 1) -> bool:
        df = self._bars.get(symbol)
        return df is not None and len(df) >= min_bars and df.index[-1] == self._asof

    def bars(self, symbol: str, lookback: int | None = None) -> BarFrame:
        df = self._bars.get(symbol)
        if df is None:
            return pd.DataFrame(columns=BAR_COLUMNS)
        return (df if lookback is None else df.iloc[-lookback:]).copy()

    def close(self, symbol: str, lookback: int | None = None) -> pd.Series:
        return self.bars(symbol, lookback)["close"]

    def close_array(self, symbol: str, lookback: int | None = None) -> np.ndarray:
        """Closes as a read-only numpy array (fast path for indicator math)."""
        df = self._bars.get(symbol)
        if df is None:
            return np.empty(0)
        arr = df["close"].to_numpy()
        arr = arr if lookback is None else arr[-lookback:]
        out = arr.view()
        out.flags.writeable = False
        return out

    def closes(self, lookback: int | None = None) -> pd.DataFrame:
        return pd.DataFrame({s: self.close(s, lookback) for s in self._bars})

    def last_price(self, symbol: str) -> float | None:
        df = self._bars.get(symbol)
        if df is None or df.empty:
            return None
        return float(df["close"].iloc[-1])

    @property
    def current_weights(self) -> dict[str, float]:
        """Account weights at the previous close (useful for 'rebalance only if...' logic)."""
        return dict(self._weights)


# --------------------------------------------------------------------------- strategy
class Strategy(ABC):
    """Turns market data into target portfolio weights. Never places orders.

    Subclasses set ``meta`` and ``defaults``. Params from YAML override defaults;
    unknown params are an error so typos don't silently do nothing.
    """

    name: ClassVar[str] = "unnamed"
    meta: ClassVar[StrategyMeta]
    defaults: ClassVar[dict[str, Any]] = {}
    #: Values to try in walk-forward / CV / stability tests (validation engine).
    param_grid: ClassVar[dict[str, list[Any]]] = {}
    #: Other universes to test on (cross-market out-of-sample check).
    cross_markets: ClassVar[list[list[str]]] = []

    def __init__(self, universe: Sequence[str] | None = None, **params: Any) -> None:
        unknown = set(params) - set(self.defaults)
        if unknown:
            raise TypeError(f"unknown params {sorted(unknown)}; allowed: {sorted(self.defaults)}")
        self.params: dict[str, Any] = {**self.defaults, **params}
        self.universe: list[str] = [s.upper() for s in (universe or self.meta.universe)]

    @property
    def warmup_bars(self) -> int:
        """Completed bars needed before the strategy can act (used to fetch enough history)."""
        return 0

    @abstractmethod
    def target_weights(self, data: DataView) -> TargetWeights | None:
        """symbol -> weight of this strategy's capital. Missing symbols mean 0.

        Return ``None`` for "no change today" (e.g. only rebalance monthly).
        """


# --------------------------------------------------------------------------- risk
@dataclass
class RiskContext:
    """Everything a risk rule may look at. Rules must not call the broker."""

    asof: pd.Timestamp
    account: Account
    prices: dict[str, float]
    start_of_day_equity: float
    start_of_week_equity: float
    orders_today: int
    pending: list[Order] = field(default_factory=list)
    allow_short: bool = False
    allow_margin: bool = False
    is_etf: Callable[[str], bool] = lambda s: False

    @property
    def equity(self) -> float:
        return self.account.equity(self.prices)

    def projected_qty(self, symbol: str) -> float:
        pos = self.account.positions.get(symbol)
        qty = pos.qty if pos else 0.0
        for o in self.pending:
            if o.symbol == symbol:
                qty += o.qty if o.side == "buy" else -o.qty
        return qty

    def projected_gross_exposure(self) -> float:
        symbols = set(self.account.positions) | {o.symbol for o in self.pending}
        return sum(abs(self.projected_qty(s)) * self.prices.get(s, 0.0) for s in symbols)

    def projected_cash(self) -> float:
        cash = self.account.cash
        for o in self.pending:
            px = self.prices.get(o.symbol, 0.0)
            cash += -o.qty * px if o.side == "buy" else o.qty * px
        return cash


class RiskRule(ABC):
    """One check: approve, resize (smaller qty) or reject, always with a reason."""

    name: ClassVar[str] = "unnamed"

    @abstractmethod
    def check(self, order: Order, ctx: RiskContext) -> RiskDecision: ...


# --------------------------------------------------------------------------- broker
class Broker(ABC):
    """Where orders go. Only the engine, after risk review, calls submit_order."""

    name: ClassVar[str] = "unnamed"

    @abstractmethod
    def get_account(self) -> Account: ...

    @abstractmethod
    def submit_order(self, order: Order) -> str:
        """Submit and return an id. Must be idempotent on client_order_id."""

    @abstractmethod
    def cancel_all_orders(self) -> int: ...

    @abstractmethod
    def open_orders(self) -> list[Order]: ...

    def recent_fills(self) -> Sequence[Fill]:
        return []


# --------------------------------------------------------------------------- alerts
class Notifier(ABC):
    name: ClassVar[str] = "unnamed"

    @abstractmethod
    def send(self, event: str, message: str, data: dict[str, Any] | None = None) -> None: ...
