"""Simulated broker for backtests. Same interface as the real broker.

Orders decided at a session's close fill at the OPEN of the next session's bar for that
symbol, adjusted by the slippage model, plus commission. If that bar is missing
the order is cancelled (never filled at a guessed price).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pandas as pd
import structlog

from tradeplat.core import registry
from tradeplat.core.interfaces import Broker
from tradeplat.core.models import Account, Fill, Order, Position, Side
from tradeplat.core.registry import register_broker

log = structlog.get_logger("sim_broker")


@register_broker("sim")
class SimBroker(Broker):
    def __init__(
        self,
        initial_cash: float = 100_000.0,
        slippage: Any = None,
        commission: Any = None,
    ) -> None:
        self.account = Account(cash=float(initial_cash))
        self.slippage = slippage or registry.create("slippage", "none")
        self.commission = commission or registry.create("commission", "zero")
        self._pending: dict[str, Order] = {}
        self._seen: set[str] = set()
        self.fills: list[Fill] = []
        self.cancelled: list[tuple[Order, str]] = []

    # --- Broker interface -------------------------------------------------
    def get_account(self) -> Account:
        return Account(
            cash=self.account.cash,
            positions={s: Position(p.symbol, p.qty, p.avg_price) for s, p in self.account.positions.items()},
        )

    def submit_order(self, order: Order) -> str:
        if order.client_order_id in self._seen:
            return order.client_order_id  # idempotent: duplicate submit is a no-op
        self._seen.add(order.client_order_id)
        self._pending[order.client_order_id] = order
        return order.client_order_id

    def cancel_all_orders(self) -> int:
        n = len(self._pending)
        for o in self._pending.values():
            self.cancelled.append((o, "cancel_all"))
        self._pending.clear()
        return n

    def open_orders(self) -> list[Order]:
        return list(self._pending.values())

    def recent_fills(self) -> Sequence[Fill]:
        return list(self.fills)

    # --- Simulation -------------------------------------------------------
    def fill_pending(self, bar_start: pd.Timestamp, bars: dict[str, pd.DataFrame]) -> list[Fill]:
        """Fill every pending order at the open of the bar starting at ``bar_start``."""
        new: list[Fill] = []
        orders = sorted(self._pending.values(), key=lambda o: o.side != Side.SELL)  # sells first
        self._pending.clear()
        for o in orders:
            df = bars.get(o.symbol)
            if df is None or bar_start not in df.index:
                self.cancelled.append((o, "no bar to fill at"))
                log.warning("sim_cancel_no_bar", symbol=o.symbol, at=str(bar_start))
                continue
            row = df.loc[bar_start]
            price = self.slippage.apply(float(row["open"]), o.side, o.qty, float(row["volume"]))
            fee = self.commission.cost(price, o.qty)
            qty = o.qty
            if o.side == Side.BUY:
                # Gap-up at the open can make a buy unaffordable; trim rather than borrow.
                affordable = max(0.0, (self.account.cash - fee) / price)
                if qty > affordable:
                    qty = float(int(affordable))
                    if qty <= 0:
                        self.cancelled.append((o, "insufficient cash at fill"))
                        continue
            fill = Fill(o.client_order_id, o.symbol, o.side, qty, price, fee, bar_start.to_pydatetime(), o.reason)
            self._apply(fill)
            new.append(fill)
        self.fills.extend(new)
        return new

    def _apply(self, f: Fill) -> None:
        pos = self.account.positions.get(f.symbol)
        signed = f.qty if f.side == Side.BUY else -f.qty
        self.account.cash -= signed * f.price + f.commission
        if pos is None:
            self.account.positions[f.symbol] = Position(f.symbol, signed, f.price)
            return
        new_qty = pos.qty + signed
        if abs(new_qty) < 1e-9:
            del self.account.positions[f.symbol]
        elif (pos.qty > 0) == (signed > 0):
            pos.avg_price = (pos.qty * pos.avg_price + signed * f.price) / new_qty
            pos.qty = new_qty
        else:
            pos.qty = new_qty  # reducing: average cost unchanged
