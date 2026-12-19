"""Event-driven daily backtest.

For each session d:
  1. fill orders decided at the previous close at d's OPEN (+ slippage, commission)
  2. mark the account at d's CLOSE
  3. run the shared engine cycle with a DataView that ends at d (signals on the close)

The same ``run_cycle`` and RiskManager are used in paper/live.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta

import pandas as pd
import structlog

from tradeplat.backtest import metrics
from tradeplat.backtest.metrics import Trade, round_trips
from tradeplat.core import registry
from tradeplat.core.clock import sessions as nyse_sessions
from tradeplat.core.config import AppConfig, StrategySpecFull
from tradeplat.core.engine import run_cycle
from tradeplat.core.interfaces import DataView, Strategy
from tradeplat.core.models import BarFrame, Fill, Order, RiskDecision
from tradeplat.data.market import DataReport, MarketData
from tradeplat.execution.sim_broker import SimBroker
from tradeplat.risk.manager import RiskManager

log = structlog.get_logger("backtest")


@dataclass
class BacktestResult:
    name: str
    start: date
    end: date
    equity: pd.Series
    exposure: pd.Series
    fills: list[Fill]
    rejected: list[tuple[pd.Timestamp, Order, RiskDecision]]
    cancelled: list[tuple[Order, str]]
    metrics: dict[str, float] = field(default_factory=dict)
    data_report: DataReport | None = None
    final_marks: dict[str, float] = field(default_factory=dict)

    @property
    def trades(self) -> list[Trade]:
        idx = pd.DatetimeIndex(self.equity.index)
        return round_trips(self.fills, idx, self.final_marks, idx[-1] if len(idx) else None)


def build_strategy(spec: StrategySpecFull) -> Strategy:
    s = registry.create("strategy", spec.name, universe=spec.universe, **spec.params)
    return s  # type: ignore[no-any-return]


def build_risk(cfg: AppConfig, enabled: bool = True) -> RiskManager:
    rules = [registry.create("risk", r.name, **r.params) for r in cfg.risk] if enabled else []
    return RiskManager(rules)


def run_backtest(
    cfg: AppConfig,
    specs: list[StrategySpecFull],
    start: date,
    end: date,
    market: MarketData | None = None,
    apply_risk: bool = True,
    name: str | None = None,
    bars: dict[str, BarFrame] | None = None,
    extra_delay_bars: int = 0,
) -> BacktestResult:
    market = market or MarketData(cfg)
    strategies = [(spec, build_strategy(spec)) for spec in specs]
    universe = sorted({s for _, st in strategies for s in st.universe})
    warmup = max((st.warmup_bars for _, st in strategies), default=0)
    fetch_start = start - timedelta(days=int(warmup * 1.6) + 30)

    report = None
    if bars is None:
        bars, report = market.daily(universe, fetch_start, end)
    sess = nyse_sessions(fetch_start, end + timedelta(days=10))
    run_days = sess[(sess >= pd.Timestamp(start)) & (sess <= pd.Timestamp(end))]
    if len(run_days) == 0:
        raise ValueError(f"no trading sessions between {start} and {end}")

    ex = cfg.execution
    broker = SimBroker(
        initial_cash=cfg.backtest.initial_cash,
        slippage=registry.create("slippage", ex.slippage.name, **ex.slippage.params),
        commission=registry.create("commission", ex.commission.name, **ex.commission.params),
    )
    risk = build_risk(cfg, apply_risk)
    etfs = cfg.etfs() if apply_risk else set()

    equity: dict[pd.Timestamp, float] = {}
    exposure: dict[pd.Timestamp, float] = {}
    rejected: list[tuple[pd.Timestamp, Order, RiskDecision]] = []
    last_close: dict[str, float] = {}
    sod_equity = wk_equity = cfg.backtest.initial_cash
    prev_day: pd.Timestamp | None = None
    orders_today = 0  # daily strategies trade once per session, so this is always 0 at decision time

    for day in run_days:
        # 1) fills at today's open
        broker.fill_pending(day, bars)

        # 2) mark to market at today's close
        for s, df in bars.items():
            if day in df.index:
                last_close[s] = float(df["close"].loc[day])
        acct = broker.get_account()
        eq = acct.equity(last_close)
        if prev_day is not None:
            if day.isocalendar().week != prev_day.isocalendar().week:
                wk_equity = equity[prev_day]
            sod_equity = equity[prev_day]
        equity[day] = eq
        exposure[day] = acct.market_value(last_close) / eq if eq > 0 else 0.0

        # 3) decide at today's close
        # Execution-delay stress: decide on data that is `extra_delay_bars` sessions old, so a
        # signal from the close of t is filled at the open of t+1+delay (no peeking either way).
        asof = day if extra_delay_bars == 0 else sess[max(0, int(sess.searchsorted(day)) - extra_delay_bars)]
        view = DataView(bars, asof, acct.weights(last_close), sess)
        # Risk uses the same equity baseline that will be live tomorrow: today's start.
        res = run_cycle(
            view,
            strategies,
            risk,
            broker,
            cfg,
            sod_equity,
            wk_equity,
            orders_today,
            is_etf=lambda s: s in etfs,
        )
        if res.risk:
            rejected += [(day, o, d) for o, d in res.risk.rejected]
        prev_day = day

    eq_s = pd.Series(equity, name="equity")
    bench = None
    if "SPY" in bars:
        bench = bars["SPY"]["close"]
    result = BacktestResult(
        name=name or "+".join(s.name for s in specs),
        start=start,
        end=end,
        equity=eq_s,
        exposure=pd.Series(exposure),
        fills=broker.fills,
        rejected=rejected,
        cancelled=broker.cancelled,
        data_report=report,
        final_marks=dict(last_close),
    )
    result.metrics = metrics.compute(
        eq_s, broker.fills, result.exposure, bench, pd.DatetimeIndex(eq_s.index), marks=dict(last_close)
    )
    return result
