"""MarketData: the one place the rest of the code asks for bars.

    provider chain (per dataset) -> cache -> clean -> proxy splice -> gap check

Returns the bars plus a DataReport saying where each series came from, what was
spliced and what was missing. Reports print this so nothing about the data is hidden.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta

import pandas as pd
import structlog
from sqlalchemy import create_engine

from tradeplat.core import registry
from tradeplat.core.clock import sessions, today_ny
from tradeplat.core.config import AppConfig, PluginSpec
from tradeplat.core.errors import ConfigError, DataError, DataGapError
from tradeplat.core.interfaces import DataProvider
from tradeplat.core.models import BarFrame, Mode
from tradeplat.data.cache import BarCache
from tradeplat.data.normalize import clip, empty_bars
from tradeplat.data.proxies import DEFAULT_PROXIES, Splice, splice

log = structlog.get_logger("data")


@dataclass
class DataReport:
    provider_used: dict[str, str] = field(default_factory=dict)
    splices: list[Splice] = field(default_factory=list)
    missing_pct: dict[str, float] = field(default_factory=dict)
    first_date: dict[str, str] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def lines(self) -> list[str]:
        out = [f"{s}: {p} (from {self.first_date.get(s, '?')})" for s, p in sorted(self.provider_used.items())]
        out += [f"splice  {sp.describe()}" for sp in self.splices]
        out += [f"gaps    {s}: {p:.2f}% sessions missing" for s, p in sorted(self.missing_pct.items()) if p > 0]
        out += self.notes
        return out


class MarketData:
    def __init__(self, cfg: AppConfig, providers: dict[str, list[DataProvider]] | None = None):
        self.cfg = cfg
        self._providers = providers or {ds: [self._make(p) for p in chain] for ds, chain in cfg.data.providers.items()}
        self.cache: BarCache | None = None
        if cfg.data.cache:
            url = cfg.storage.url
            if url.startswith("sqlite:///"):
                from pathlib import Path

                Path(url.removeprefix("sqlite:///")).parent.mkdir(parents=True, exist_ok=True)
            self.cache = BarCache(create_engine(url))
        self.proxies = DEFAULT_PROXIES if cfg.data.proxies is None else cfg.data.proxies

    @staticmethod
    def _make(spec: PluginSpec) -> DataProvider:
        p = registry.create("data", spec.name, **spec.params)
        return p  # type: ignore[no-any-return]

    def chain(self, dataset: str) -> list[DataProvider]:
        chain = self._providers.get(dataset)
        if not chain:
            raise ConfigError(f"no provider configured for dataset '{dataset}' (data.providers.{dataset})")
        if self.cfg.mode in (Mode.PAPER, Mode.LIVE):
            chain = [p for p in chain if not p.research_only]
            if not chain:
                raise ConfigError(
                    f"dataset '{dataset}' has only research-only providers; not allowed in {self.cfg.mode}"
                )
        return chain

    # ------------------------------------------------------------------ fetching
    def _fetch_one(self, provider: DataProvider, symbol: str, start: date, end: date) -> BarFrame:
        name = provider.name
        if self.cache is None:
            return provider.daily_bars([symbol], start, end).get(symbol, empty_bars())
        fresh_until = today_ny().date() - timedelta(days=1)
        if self.cache.covers(name, symbol, start, end, fresh_until):
            return self.cache.load(name, symbol, start, end)
        cov = self.cache.coverage(name, symbol)
        f_start, f_end = (min(start, cov[0]), max(end, cov[1])) if cov else (start, end)
        df = provider.daily_bars([symbol], f_start, f_end).get(symbol, empty_bars())
        self.cache.replace(name, symbol, df, f_start, f_end)
        return clip(df, start, end)

    def _fetch(self, dataset: str, symbol: str, start: date, end: date, report: DataReport) -> BarFrame:
        errors = []
        for p in self.chain(dataset):
            try:
                df = self._fetch_one(p, symbol, start, end)
            except (DataError, ConfigError) as e:
                errors.append(f"{p.name}: {e}")
                log.warning("provider_failed", provider=p.name, symbol=symbol, error=str(e)[:200])
                continue
            if not df.empty:
                report.provider_used[symbol] = p.name
                return df
            errors.append(f"{p.name}: no data")
        raise DataError(f"no provider returned {dataset} for {symbol}: " + " | ".join(errors))

    def daily(
        self,
        symbols: list[str],
        start: date,
        end: date,
        dataset: str = "equity_daily",
        allow_missing_symbols: bool = False,
    ) -> tuple[dict[str, BarFrame], DataReport]:
        """Daily bars for ``symbols`` in [start, end], spliced and gap-checked."""
        report = DataReport()
        out: dict[str, BarFrame] = {}
        for sym in symbols:
            try:
                df = self._fetch(dataset, sym, start, end, report)
            except DataError:
                if allow_missing_symbols:
                    report.notes.append(f"missing  {sym}: no data from any provider")
                    continue
                raise
            proxy = self.proxies.get(sym)
            if proxy and dataset == "equity_daily" and df.index[0] > pd.Timestamp(start) + pd.Timedelta(days=7):
                try:
                    pdf = self._fetch(dataset, proxy, start, end, DataReport())
                    df, sp = splice(sym, df, proxy, pdf)
                    if sp:
                        report.splices.append(sp)
                except DataError as e:
                    report.notes.append(f"proxy    {sym}<-{proxy} unavailable: {e}")
            out[sym] = df
            report.first_date[sym] = str(df.index[0].date())
        self._check_gaps(out, end, report, strict=(dataset == "equity_daily"))
        return out, report

    def _check_gaps(self, bars: dict[str, BarFrame], end: date, report: DataReport, strict: bool) -> None:
        bad = []
        for sym, df in bars.items():
            if df.empty:
                continue
            expected = sessions(df.index[0], min(pd.Timestamp(end), df.index[-1]))
            missing = expected.difference(df.index)
            pct = 100 * len(missing) / max(1, len(expected))
            report.missing_pct[sym] = pct
            if strict and pct > self.cfg.data.max_missing_pct:
                bad.append(f"{sym} {pct:.2f}% (e.g. {missing[0].date()})")
        if bad:
            raise DataGapError(
                f"too many missing sessions (limit {self.cfg.data.max_missing_pct}%): {', '.join(bad)}. "
                "Refusing to continue rather than guess."
            )
