"""Shared state for one validation run: data loaded once, grid runs cached, helpers."""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from datetime import date, timedelta
from enum import StrEnum
from pathlib import Path
from typing import Any

import pandas as pd

from tradeplat.backtest.runner import BacktestResult, run_backtest
from tradeplat.core import registry
from tradeplat.core.config import AppConfig, PluginSpec, StrategySpecFull
from tradeplat.core.models import BarFrame
from tradeplat.data.market import DataReport, MarketData
from tradeplat.validation.stats import sharpe
from tradeplat.validation.trials import TrialRegistry


class Status(StrEnum):
    PASS = "PASS"
    FAIL = "FAIL"
    SKIP = "SKIP"
    INFO = "INFO"
    PENDING = "PENDING"


@dataclass
class StepResult:
    step: str
    title: str
    status: Status
    reason: str
    details: dict[str, Any] = field(default_factory=dict)
    artifacts: list[str] = field(default_factory=list)


ParamKey = tuple[tuple[str, Any], ...]


def _key(params: dict[str, Any]) -> ParamKey:
    return tuple(sorted(params.items()))


@dataclass
class ValidationContext:
    cfg: AppConfig
    spec: StrategySpecFull
    strategy_cls: type
    version: str
    market: MarketData
    trials: TrialRegistry
    out_dir: Path
    apply_risk: bool = True
    bars: dict[str, BarFrame] = field(default_factory=dict)
    data_report: DataReport | None = None
    _runs: dict[tuple[Any, ...], BacktestResult] = field(default_factory=dict)
    _loaded: dict[str, tuple[date, date]] = field(default_factory=dict)

    # ------------------------------------------------------------------ periods
    @property
    def is_start(self) -> date:
        return self.cfg.backtest.in_sample.start

    @property
    def is_end(self) -> date:
        return self.cfg.backtest.in_sample.end

    @property
    def oos_start(self) -> date:
        return self.cfg.backtest.validation.start

    @property
    def oos_end(self) -> date:
        return self.cfg.backtest.validation.end

    # ------------------------------------------------------------------ params
    @property
    def base_params(self) -> dict[str, Any]:
        return {**self.strategy_cls.defaults, **self.spec.params}  # type: ignore[attr-defined]

    @property
    def universe(self) -> list[str]:
        return list(self.spec.universe or self.strategy_cls.meta.universe)  # type: ignore[attr-defined]

    def grid(self) -> list[dict[str, Any]]:
        g = self.cfg.validation.grids.get(self.spec.name) or self.strategy_cls.param_grid  # type: ignore[attr-defined]
        if not g:
            return []
        names = list(g)
        return [
            {**self.base_params, **dict(zip(names, combo, strict=True))} for combo in itertools.product(*g.values())
        ]

    def grid_axes(self) -> dict[str, list[Any]]:
        return dict(self.cfg.validation.grids.get(self.spec.name) or self.strategy_cls.param_grid)  # type: ignore[attr-defined]

    def cross_markets(self) -> list[list[str]]:
        return self.cfg.validation.cross_markets.get(self.spec.name) or list(self.strategy_cls.cross_markets)  # type: ignore[attr-defined]

    # ------------------------------------------------------------------ data
    def load(self, symbols: list[str], start: date, end: date) -> dict[str, BarFrame]:
        """Bars for ``symbols`` covering [start - warmup, end]. Re-fetches if a later end is needed."""
        want_start = min(start, self.is_start) - timedelta(days=500)
        want_end = max(end, self.oos_end)
        need = [
            s
            for s in symbols
            if s not in self._loaded or self._loaded[s][0] > want_start or self._loaded[s][1] < want_end
        ]
        if need:
            got, rep = self.market.daily(need, want_start, want_end, allow_missing_symbols=True)
            self.bars.update(got)
            for s in need:
                self._loaded[s] = (want_start, want_end)
            self._merge_report(rep)
        return {s: self.bars[s] for s in symbols if s in self.bars}

    def _merge_report(self, rep: DataReport) -> None:
        if self.data_report is None:
            self.data_report = rep
            return
        self.data_report.provider_used.update(rep.provider_used)
        self.data_report.splices += [sp for sp in rep.splices if sp not in self.data_report.splices]
        self.data_report.missing_pct.update(rep.missing_pct)
        self.data_report.first_date.update(rep.first_date)
        self.data_report.notes += [n for n in rep.notes if n not in self.data_report.notes]

    # ------------------------------------------------------------------ runs
    def run(
        self,
        start: date,
        end: date,
        params: dict[str, Any] | None = None,
        universe: list[str] | None = None,
        cost_multiplier: float = 1.0,
        delay: int = 0,
        kind: str = "run",
    ) -> BacktestResult:
        params = dict(params or self.base_params)
        uni = list(universe or self.universe)
        key = (start, end, _key(params), tuple(uni), cost_multiplier, delay, self.apply_risk)
        if key in self._runs:
            return self._runs[key]
        bars = self.load(uni, start, end)
        cfg = self._cfg_with_costs(cost_multiplier)
        spec = StrategySpecFull(name=self.spec.name, params=params, universe=uni)
        res = run_backtest(cfg, [spec], start, end, bars=bars, apply_risk=self.apply_risk, extra_delay_bars=delay)
        self._runs[key] = res
        rets = daily_returns(res)
        self.trials.record(
            self.spec.name,
            self.version,
            params,
            uni,
            kind,
            str(start),
            str(end),
            sharpe(rets, annualize=False),
            len(rets),
        )
        return res

    def _cfg_with_costs(self, mult: float) -> AppConfig:
        if mult == 1.0:
            return self.cfg
        cfg = self.cfg.model_copy(deep=True)
        ex = cfg.execution
        ex.slippage = _scale(ex.slippage, mult)
        ex.commission = _scale(ex.commission, mult)
        if ex.slippage.name == "none":
            ex.slippage = PluginSpec(name="fixed_bps", params={"bps": 5 * (mult - 1)})
        if ex.commission.name == "zero":
            # Alpaca stocks are commission-free; stress with a small per-share fee instead of 2x zero.
            ex.commission = PluginSpec(name="per_share", params={"rate": 0.005 * (mult - 1), "minimum": 0.0})
        registry.create("slippage", ex.slippage.name, **ex.slippage.params)  # validate
        return cfg


def _scale(spec: PluginSpec, mult: float) -> PluginSpec:
    params = {
        k: (v * mult if isinstance(v, int | float) and not isinstance(v, bool) else v) for k, v in spec.params.items()
    }
    return PluginSpec(name=spec.name, params=params)


def daily_returns(res: BacktestResult) -> pd.Series:
    return res.equity.pct_change().dropna()


def slice_returns(r: pd.Series, start: date, end: date) -> pd.Series:
    return r[(r.index >= pd.Timestamp(start)) & (r.index <= pd.Timestamp(end))]
