"""Built-in risk rules, configured by name in the ``risk:`` list of the YAML.

Sells that only shrink an existing long are always allowed by the size limits,
so the bot can always get smaller.
"""

from __future__ import annotations

import math

from tradeplat.core.interfaces import RiskContext, RiskRule
from tradeplat.core.models import Order, RiskDecision, Side
from tradeplat.core.registry import register_risk_rule


def _reduces_risk(order: Order, ctx: RiskContext) -> bool:
    cur = ctx.projected_qty(order.symbol)
    return order.side == Side.SELL and cur > 0 and order.qty <= cur + 1e-9


def _pct(v: float, name: str = "limit") -> float:
    v = float(v)
    if not math.isfinite(v) or v < 0:
        raise ValueError(f"{name} must be a non-negative number")
    return v


def _trim(rule: str, order: Order, max_qty: float, why_reject: str, why_trim: str) -> RiskDecision:
    max_qty = math.floor(max_qty + 1e-9) if max_qty > 0 else 0
    if order.qty <= max_qty + 1e-9:
        return RiskDecision.approve(rule)
    if max_qty <= 0:
        return RiskDecision.reject(rule, why_reject)
    return RiskDecision.resize(rule, max_qty, why_trim)


@register_risk_rule("max_position_pct")
class MaxPositionPct(RiskRule):
    """Single ticker at most ``limit`` % of equity; ETFs use ``etf_limit`` if given."""

    def __init__(self, limit: float, etf_limit: float | None = None) -> None:
        self.limit = _pct(limit)
        self.etf_limit = _pct(etf_limit, "etf_limit") if etf_limit is not None else None

    def check(self, order: Order, ctx: RiskContext) -> RiskDecision:
        if order.side == Side.SELL:
            return RiskDecision.approve(self.name)
        limit = self.etf_limit if (self.etf_limit is not None and ctx.is_etf(order.symbol)) else self.limit
        px = ctx.prices[order.symbol]
        room = ctx.equity * limit / 100 - ctx.projected_qty(order.symbol) * px
        return _trim(
            self.name,
            order,
            room / px,
            f"{order.symbol} already at its {limit:g}% cap",
            f"trimmed to stay under {limit:g}% in {order.symbol}",
        )


@register_risk_rule("max_gross_exposure_pct")
class MaxGrossExposurePct(RiskRule):
    """Total |positions| at most ``limit`` % of equity (100 = no leverage)."""

    def __init__(self, limit: float) -> None:
        self.limit = _pct(limit)

    def check(self, order: Order, ctx: RiskContext) -> RiskDecision:
        if _reduces_risk(order, ctx):
            return RiskDecision.approve(self.name)
        px = ctx.prices[order.symbol]
        room = ctx.equity * self.limit / 100 - ctx.projected_gross_exposure()
        return _trim(
            self.name,
            order,
            room / px,
            f"gross exposure already at {self.limit:g}%",
            f"trimmed to keep exposure <= {self.limit:g}%",
        )


@register_risk_rule("daily_loss_halt_pct")
class DailyLossHaltPct(RiskRule):
    """Down ``limit`` % since the previous close -> reject every order until the next session."""

    def __init__(self, limit: float) -> None:
        self.limit = _pct(limit)

    def check(self, order: Order, ctx: RiskContext) -> RiskDecision:
        if ctx.start_of_day_equity <= 0:
            return RiskDecision.reject(self.name, "start-of-day equity unknown; failing safe")
        loss = 100 * (ctx.start_of_day_equity - ctx.equity) / ctx.start_of_day_equity
        if loss >= self.limit:
            return RiskDecision.reject(self.name, f"daily loss {loss:.2f}% >= {self.limit:g}%; halted for today")
        return RiskDecision.approve(self.name)


@register_risk_rule("weekly_loss_halt_pct")
class WeeklyLossHaltPct(RiskRule):
    """Down ``limit`` % since the start of the week -> reject every order.

    In paper/live this trips a persisted halt that only ``tp resume`` clears.
    In backtests the halt lasts until the next week (there is nobody to review).
    """

    def __init__(self, limit: float) -> None:
        self.limit = _pct(limit)

    def check(self, order: Order, ctx: RiskContext) -> RiskDecision:
        if ctx.start_of_week_equity <= 0:
            return RiskDecision.reject(self.name, "start-of-week equity unknown; failing safe")
        loss = 100 * (ctx.start_of_week_equity - ctx.equity) / ctx.start_of_week_equity
        if loss >= self.limit:
            return RiskDecision.reject(self.name, f"weekly loss {loss:.2f}% >= {self.limit:g}%; halted for review")
        return RiskDecision.approve(self.name)


@register_risk_rule("max_orders_per_day")
class MaxOrdersPerDay(RiskRule):
    def __init__(self, limit: int) -> None:
        self.limit = int(_pct(limit))

    def check(self, order: Order, ctx: RiskContext) -> RiskDecision:
        used = ctx.orders_today + len(ctx.pending)
        if used >= self.limit:
            return RiskDecision.reject(self.name, f"{used} orders today (limit {self.limit})")
        return RiskDecision.approve(self.name)


@register_risk_rule("long_only")
class LongOnly(RiskRule):
    """No short positions unless execution.allow_short is true."""

    def check(self, order: Order, ctx: RiskContext) -> RiskDecision:
        if ctx.allow_short or order.side == Side.BUY:
            return RiskDecision.approve(self.name)
        cur = ctx.projected_qty(order.symbol)
        return _trim(
            self.name,
            order,
            cur,
            f"would open a short in {order.symbol}",
            "trimmed sell to avoid going short",
        )


@register_risk_rule("no_margin")
class NoMargin(RiskRule):
    """Buys must be covered by cash unless execution.allow_margin is true."""

    def check(self, order: Order, ctx: RiskContext) -> RiskDecision:
        if ctx.allow_margin or order.side == Side.SELL:
            return RiskDecision.approve(self.name)
        px = ctx.prices[order.symbol]
        return _trim(
            self.name,
            order,
            ctx.projected_cash() / px,
            "not enough cash (margin disabled)",
            "trimmed to available cash (margin disabled)",
        )


@register_risk_rule("max_order_value")
class MaxOrderValue(RiskRule):
    """Trim any single risk-adding order above ``limit`` dollars (useful as a live canary)."""

    def __init__(self, limit: float) -> None:
        self.limit = _pct(limit)

    def check(self, order: Order, ctx: RiskContext) -> RiskDecision:
        if _reduces_risk(order, ctx):
            return RiskDecision.approve(self.name)
        px = ctx.prices[order.symbol]
        return _trim(
            self.name,
            order,
            self.limit / px,
            f"one share costs more than ${self.limit:,.0f}",
            f"trimmed to ${self.limit:,.0f} per order",
        )
