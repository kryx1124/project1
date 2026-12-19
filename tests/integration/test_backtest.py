from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from tradeplat.backtest.report import write_report
from tradeplat.backtest.runner import run_backtest
from tradeplat.core.config import StrategySpecFull
from tradeplat.core.interfaces import DataView, Strategy
from tradeplat.core.models import Horizon, StrategyMeta
from tradeplat.core.registry import register_strategy
from tradeplat.data.market import MarketData

SEEN: list[tuple[pd.Timestamp, pd.Timestamp]] = []


@register_strategy("_spy_probe")
class Probe(Strategy):
    """Records what it can see; holds SPY when yesterday's close > the one before."""

    meta = StrategyMeta(id="T", title="probe", family="test", horizon=Horizon.SWING, universe=("SPY",))
    defaults: dict = {}

    def target_weights(self, data: DataView):
        c = data.close("SPY")
        SEEN.append((data.asof, c.index[-1]))
        if len(c) < 3:
            return {}
        return {"SPY": 1.0} if c.iloc[-1] > c.iloc[-2] else {}


def test_strategy_never_sees_future(cfg):
    SEEN.clear()
    run_backtest(cfg, [StrategySpecFull(name="_spy_probe")], date(2010, 1, 1), date(2010, 6, 30), apply_risk=False)
    assert SEEN and all(last <= asof for asof, last in SEEN)


def test_changing_future_data_does_not_change_past_decisions(cfg):
    md = MarketData(cfg)
    bars, _ = md.daily(["SPY"], date(2009, 6, 1), date(2010, 12, 31))
    r1 = run_backtest(
        cfg,
        [StrategySpecFull(name="_spy_probe")],
        date(2010, 1, 1),
        date(2010, 12, 31),
        apply_risk=False,
        bars={"SPY": bars["SPY"].copy()},
    )
    cut = pd.Timestamp("2010-07-01")
    shocked = bars["SPY"].copy()
    shocked.loc[shocked.index >= cut, ["open", "high", "low", "close"]] *= np.linspace(
        0.5, 2, (shocked.index >= cut).sum()
    )[:, None]
    r2 = run_backtest(
        cfg,
        [StrategySpecFull(name="_spy_probe")],
        date(2010, 1, 1),
        date(2010, 12, 31),
        apply_risk=False,
        bars={"SPY": shocked},
    )

    def before(r):
        return [(f.symbol, f.side, f.qty, round(f.price, 6)) for f in r.fills if pd.Timestamp(f.filled_at) < cut]

    assert before(r1) == before(r2)
    pd.testing.assert_series_equal(r1.equity[r1.equity.index < cut], r2.equity[r2.equity.index < cut])


def test_fills_happen_at_next_open(cfg):
    r = run_backtest(
        cfg, [StrategySpecFull(name="buy_and_hold")], date(2012, 1, 3), date(2012, 2, 28), apply_risk=False
    )
    first = r.fills[0]
    assert pd.Timestamp(first.filled_at) == pd.Timestamp("2012-01-04")  # decided Jan 3 close
    assert r.equity.iloc[0] == pytest.approx(100_000)


def test_risk_caps_are_enforced_in_backtests(cfg):
    cfg.risk = [type(cfg.risk[0])(name="max_position_pct", params={"limit": 5})]
    r = run_backtest(cfg, [StrategySpecFull(name="buy_and_hold")], date(2012, 1, 3), date(2012, 12, 31))
    assert r.exposure.max() < 0.06
    r2 = run_backtest(
        cfg, [StrategySpecFull(name="buy_and_hold")], date(2012, 1, 3), date(2012, 12, 31), apply_risk=False
    )
    assert r2.exposure.mean() > 0.95


def test_execution_delay_stress_uses_older_signal(cfg):
    from tradeplat.core.clock import sessions

    SEEN.clear()
    run_backtest(cfg, [StrategySpecFull(name="_spy_probe")], date(2012, 3, 1), date(2012, 3, 30), apply_risk=False)
    base = list(SEEN)
    SEEN.clear()
    run_backtest(
        cfg,
        [StrategySpecFull(name="_spy_probe")],
        date(2012, 3, 1),
        date(2012, 3, 30),
        apply_risk=False,
        extra_delay_bars=1,
    )
    delayed = list(SEEN)
    s = sessions("2012-02-01", "2012-03-30")
    assert len(base) == len(delayed)
    for (a, _), (b, last) in zip(base, delayed, strict=True):
        assert b == s[s.searchsorted(a) - 1] and last <= b


@pytest.mark.parametrize(
    "name", ["ma_crossover", "rsi2_pullback", "consecutive_down_days", "sixty_forty", "faber_gtaa"]
)
def test_every_library_strategy_runs_and_writes_report(cfg, name, tmp_path):
    r = run_backtest(cfg, [StrategySpecFull(name=name)], date(2005, 1, 3), date(2007, 12, 31))
    assert len(r.equity) > 700 and r.equity.min() > 0
    assert "sharpe" in r.metrics
    out = write_report(r, [], tmp_path)
    assert (out / "summary.md").exists() and (out / "equity.png").exists()
