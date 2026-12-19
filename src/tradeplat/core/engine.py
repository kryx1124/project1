"""One trading cycle, shared by backtest, paper and live.

    DataView -> strategies -> combined targets -> orders -> RiskManager -> broker

Nothing else submits orders: the broker is only reached here, after the
RiskManager has approved each order.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import pandas as pd
import structlog

from tradeplat.core.config import AppConfig, StrategySpec
from tradeplat.core.interfaces import Broker, DataView, RiskContext, Strategy
from tradeplat.core.models import Order, TargetWeights
from tradeplat.portfolio.rebalancer import build_orders, combine_targets
from tradeplat.risk.manager import RiskManager, RiskOutcome

log = structlog.get_logger("engine")


@dataclass
class CycleResult:
    asof: pd.Timestamp
    targets: TargetWeights | None
    proposed: list[Order] = field(default_factory=list)
    risk: RiskOutcome | None = None
    submitted: list[str] = field(default_factory=list)


def run_cycle(
    view: DataView,
    strategies: Sequence[tuple[StrategySpec, Strategy]],
    risk: RiskManager,
    broker: Broker,
    cfg: AppConfig,
    start_of_day_equity: float,
    start_of_week_equity: float,
    orders_today: int,
    is_etf: Any = lambda s: False,
) -> CycleResult:
    asof = view.asof
    account = broker.get_account()
    prices = {s: p for s in view.symbols if (p := view.last_price(s)) is not None}

    per_strategy: list[tuple[StrategySpec, TargetWeights]] = []
    for spec, strat in strategies:
        w = strat.target_weights(view)
        if w is None:
            continue  # "no change today"
        bad = {s for s in w if s not in prices}
        if bad:
            log.warning("targets_without_price", strategy=spec.name, symbols=sorted(bad))
            w = {s: v for s, v in w.items() if s not in bad}
        per_strategy.append((spec, w))
    if not per_strategy:
        return CycleResult(asof, None)

    targets = combine_targets(per_strategy)
    # Symbols held by strategies that said "no change" keep their weight.
    if len(per_strategy) < len(strategies):
        cur = account.weights(prices)
        for sym, held_w in cur.items():
            targets.setdefault(sym, held_w)
    gross = sum(abs(w) for w in targets.values())
    if gross > 1.0 + 1e-9:
        log.warning("targets_scaled", gross=round(gross, 4))
        targets = {s: w / gross for s, w in targets.items()}

    orders = build_orders(
        targets,
        account,
        prices,
        asof,
        min_trade_pct=cfg.portfolio.min_trade_pct,
        fractional=cfg.portfolio.fractional_shares,
    )
    ctx = RiskContext(
        asof=asof,
        account=account,
        prices=prices,
        start_of_day_equity=start_of_day_equity,
        start_of_week_equity=start_of_week_equity,
        orders_today=orders_today,
        allow_short=cfg.execution.allow_short,
        allow_margin=cfg.execution.allow_margin,
        is_etf=is_etf,
    )
    outcome = risk.review(orders, ctx)
    submitted = [broker.submit_order(o) for o in outcome.approved]
    if orders:
        log.info(
            "cycle",
            asof=str(asof.date()),
            targets={k: round(v, 4) for k, v in targets.items()},
            proposed=len(orders),
            approved=len(outcome.approved),
            rejected=len(outcome.rejected),
        )
    return CycleResult(asof, targets, orders, outcome, submitted)
