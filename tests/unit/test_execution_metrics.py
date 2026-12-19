from __future__ import annotations

import math
from datetime import datetime

import pandas as pd
import pytest

from tests.conftest import make_bars
from tradeplat.backtest.metrics import compute, round_trips
from tradeplat.core import registry
from tradeplat.core.models import Fill, Order, Side
from tradeplat.execution.sim_broker import SimBroker


def o(sym="A", side=Side.BUY, qty=10, cid=None):
    return Order(sym, side, qty, cid or f"{sym}-{side}-{qty}")


class TestSimBroker:
    def test_fills_at_next_open_with_slippage(self):
        bars = {"A": make_bars([100, 101, 102], open_offset=0.5)}
        b = SimBroker(10_000, slippage=registry.create("slippage", "fixed_bps", bps=10))
        b.submit_order(o())
        day = bars["A"].index[1]
        fills = b.fill_pending(day, bars)
        assert fills[0].price == pytest.approx(100.5 * 1.001)
        assert b.account.positions["A"].qty == 10
        assert b.account.cash == pytest.approx(10_000 - 10 * 100.5 * 1.001)

    def test_idempotent_submit(self):
        b = SimBroker(10_000)
        b.submit_order(o(cid="same"))
        b.submit_order(o(cid="same"))
        assert len(b.open_orders()) == 1

    def test_missing_bar_cancels(self):
        bars = {"A": make_bars([100, 101])}
        b = SimBroker(10_000)
        b.submit_order(o("B"))
        assert b.fill_pending(bars["A"].index[1], bars) == []
        assert b.cancelled[0][1] == "no bar to fill at"

    def test_gap_up_trims_to_cash(self):
        bars = {"A": make_bars([100, 200], open_offset=100)}
        b = SimBroker(1_000)
        b.submit_order(o(qty=10))
        f = b.fill_pending(bars["A"].index[1], bars)
        assert f[0].qty == 5 and b.account.cash >= 0

    def test_sells_before_buys_and_avg_cost(self):
        bars = {"A": make_bars([100, 100, 120]), "B": make_bars([50, 50, 50])}
        b = SimBroker(1_000)
        b.submit_order(o("A", qty=5))
        b.fill_pending(bars["A"].index[1], bars)
        b.submit_order(o("B", qty=10, cid="b"))
        b.submit_order(o("A", Side.SELL, 5, cid="s"))
        fills = b.fill_pending(bars["A"].index[2], bars)
        assert [f.side for f in fills] == [Side.SELL, Side.BUY]
        assert "A" not in b.account.positions

    def test_commission_models(self):
        assert registry.create("commission", "per_share", rate=0.01, minimum=1).cost(10, 50) == 1.0
        assert registry.create("commission", "pct", bps=10).cost(100, 10) == pytest.approx(1.0)


class TestMetrics:
    def test_round_trip_pnl_and_win_rate(self):
        t = [datetime(2020, 1, d) for d in (2, 3, 6, 7)]
        fills = [
            Fill("1", "A", Side.BUY, 10, 100, 1, t[0]),
            Fill("2", "A", Side.SELL, 10, 110, 1, t[1]),
            Fill("3", "A", Side.BUY, 10, 100, 0, t[2]),
            Fill("4", "A", Side.SELL, 10, 90, 0, t[3]),
        ]
        trades = round_trips(fills)
        assert [tr.pnl for tr in trades] == [98, -100]
        eq = pd.Series(
            [100.0, 110, 99, 121], index=pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-06", "2021-01-04"])
        )
        m = compute(eq, fills)
        assert m["win_rate"] == 0.5 and m["trades"] == 2
        assert m["max_drawdown"] == pytest.approx(99 / 110 - 1)
        assert m["profit_factor"] == pytest.approx(0.98)

    def test_cagr_and_sharpe_known_values(self):
        import numpy as np

        idx = pd.bdate_range("2020-01-01", periods=253)
        eq = pd.Series(100 * 1.0004 ** np.arange(253), index=idx)
        m = compute(eq, [])
        years = (idx[-1] - idx[0]).days / 365.25
        assert m["cagr"] == pytest.approx((eq.iloc[-1] / eq.iloc[0]) ** (1 / years) - 1)
        assert m["volatility"] == pytest.approx(0, abs=1e-9)
        assert m["max_drawdown"] == 0

        alt = pd.Series(100 * np.cumprod(np.where(np.arange(253) % 2, 1.01, 0.995)), index=idx)
        r = alt.pct_change().dropna()
        assert compute(alt, [])["sharpe"] == pytest.approx(r.mean() / r.std() * np.sqrt(252))

    def test_partial_scale_out_is_one_trade(self):
        t = [datetime(2020, 1, d) for d in (2, 3, 6)]
        fills = [
            Fill("1", "A", Side.BUY, 10, 100, 0, t[0]),
            Fill("2", "A", Side.SELL, 5, 110, 0, t[1]),
            Fill("3", "A", Side.SELL, 5, 120, 0, t[2]),
        ]
        tr = round_trips(fills)
        assert len(tr) == 1 and tr[0].pnl == 150 and not math.isnan(tr[0].ret)
