"""Runs every proposed order through the configured rule chain. Logs every verdict."""

from __future__ import annotations

from dataclasses import dataclass, field

import structlog

from tradeplat.core.interfaces import RiskContext, RiskRule
from tradeplat.core.models import Order, RiskDecision, Verdict

log = structlog.get_logger("risk")

# These guards always run, even if missing from config. Config can only tighten them.
MANDATORY = ("long_only", "no_margin")


@dataclass
class RiskOutcome:
    approved: list[Order] = field(default_factory=list)
    rejected: list[tuple[Order, RiskDecision]] = field(default_factory=list)
    adjustments: list[tuple[Order, RiskDecision]] = field(default_factory=list)

    @property
    def halted_by(self) -> set[str]:
        return {d.rule for _, d in self.rejected if d.rule.endswith("loss_halt_pct")}


class RiskManager:
    def __init__(self, rules: list[RiskRule]):
        from tradeplat.core import registry

        names = {r.name for r in rules}
        missing: list[RiskRule] = [registry.create("risk", n) for n in MANDATORY if n not in names]
        self.rules = [*rules, *missing]

    def review(self, orders: list[Order], ctx: RiskContext) -> RiskOutcome:
        out = RiskOutcome()
        ctx.pending = []
        for order in orders:
            if order.symbol not in ctx.prices:
                d = RiskDecision.reject("price_check", f"no current price for {order.symbol}")
                out.rejected.append((order, d))
                log.warning("order_rejected", symbol=order.symbol, rule=d.rule, reason=d.reason)
                continue
            current = order
            rejected = False
            for rule in self.rules:
                d = rule.check(current, ctx)
                if d.verdict == Verdict.REJECT:
                    out.rejected.append((current, d))
                    log.info(
                        "order_rejected",
                        symbol=current.symbol,
                        side=str(current.side),
                        qty=current.qty,
                        rule=d.rule,
                        reason=d.reason,
                    )
                    rejected = True
                    break
                if d.verdict == Verdict.RESIZE:
                    assert d.new_qty is not None
                    if d.new_qty <= 0:
                        out.rejected.append((current, d))
                        rejected = True
                        break
                    out.adjustments.append((current, d))
                    log.info(
                        "order_resized",
                        symbol=current.symbol,
                        old_qty=current.qty,
                        new_qty=d.new_qty,
                        rule=d.rule,
                        reason=d.reason,
                    )
                    current = current.with_qty(d.new_qty, d.reason)
            if not rejected:
                out.approved.append(current)
                ctx.pending.append(current)
                log.debug(
                    "order_approved",
                    symbol=current.symbol,
                    side=str(current.side),
                    qty=current.qty,
                    reason=current.reason,
                    client_order_id=current.client_order_id,
                )
        return out
