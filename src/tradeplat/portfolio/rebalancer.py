"""Turns target weights into order diffs. Strategies never size orders themselves."""

from __future__ import annotations

import math

import pandas as pd

from tradeplat.core.config import StrategySpec
from tradeplat.core.models import Account, Order, Side, TargetWeights
from tradeplat.execution.order_ids import make_client_order_id


def combine_targets(per_strategy: list[tuple[StrategySpec, TargetWeights]]) -> TargetWeights:
    """Blend strategies by their capital allocation into one account-level weight map."""
    out: dict[str, float] = {}
    for spec, weights in per_strategy:
        for sym, w in weights.items():
            if not math.isfinite(w):
                raise ValueError(f"strategy {spec.name} returned non-finite weight for {sym}")
            out[sym] = out.get(sym, 0.0) + spec.allocation * w
    return out


def build_orders(
    targets: TargetWeights,
    account: Account,
    prices: dict[str, float],
    now: pd.Timestamp,
    min_trade_pct: float = 1.0,
    fractional: bool = False,
    reasons: dict[str, str] | None = None,
) -> list[Order]:
    """Orders that move the account to ``targets``. Sells come first so buys can use the cash."""
    equity = account.equity(prices)
    if equity <= 0:
        return []
    symbols = sorted(set(targets) | set(account.positions))
    sells: list[Order] = []
    buys: list[Order] = []
    for sym in symbols:
        px = prices.get(sym)
        if px is None or px <= 0:
            continue  # no price -> no trade; never guess
        cur = account.positions[sym].qty if sym in account.positions else 0.0
        want = targets.get(sym, 0.0) * equity / px
        diff = want - cur
        if not fractional:
            diff = float(math.trunc(diff))
            # Closing a position fully should always be allowed even if tiny.
            if targets.get(sym, 0.0) == 0.0 and cur > 0:
                diff = -cur
        if diff == 0:
            continue
        is_full_exit = targets.get(sym, 0.0) == 0.0 and cur != 0
        if not is_full_exit and abs(diff) * px < equity * min_trade_pct / 100:
            continue
        side = Side.BUY if diff > 0 else Side.SELL
        qty = abs(round(diff, 6))
        why = (reasons or {}).get(sym, "")
        reason = f"target {targets.get(sym, 0.0):.2%} vs current {cur * px / equity:.2%}"
        order = Order(
            symbol=sym,
            side=side,
            qty=qty,
            client_order_id=make_client_order_id(now, sym, side, qty),
            reason=f"{why}; {reason}" if why else reason,
            created_at=now.to_pydatetime(),
        )
        (sells if side == Side.SELL else buys).append(order)
    return sells + buys
