from __future__ import annotations

import pytest
from hypothesis import given
from hypothesis import strategies as st

from tests.conftest import ctx
from tradeplat.core import registry
from tradeplat.core.models import Order, Side, Verdict
from tradeplat.risk.manager import RiskManager


def order(sym="AAA", side=Side.BUY, qty=10.0) -> Order:
    return Order(sym, side, qty, f"id-{sym}-{side}-{qty}")


def rule(name, **p):
    return registry.create("risk", name, **p)


class TestMaxPosition:
    def test_approves_within_limit(self):
        assert rule("max_position_pct", limit=5).check(order(qty=50), ctx()).verdict == Verdict.APPROVE

    def test_trims_oversized_buy(self):
        d = rule("max_position_pct", limit=5).check(order(qty=80), ctx())
        assert d.verdict == Verdict.RESIZE and d.new_qty == 50

    def test_counts_existing_position(self):
        c = ctx(cash=97_000, positions={"AAA": (30, 100.0)})
        d = rule("max_position_pct", limit=5).check(order(qty=50), c)
        assert d.verdict == Verdict.RESIZE and d.new_qty == 20

    def test_rejects_when_full(self):
        c = ctx(cash=95_000, positions={"AAA": (50, 100.0)})
        assert rule("max_position_pct", limit=5).check(order(qty=1), c).verdict == Verdict.REJECT

    def test_sells_always_allowed(self):
        c = ctx(cash=0, positions={"AAA": (1000, 100.0)})
        assert rule("max_position_pct", limit=5).check(order(side=Side.SELL, qty=10), c).verdict == Verdict.APPROVE

    def test_etf_limit_only_for_etfs(self):
        r = rule("max_position_pct", limit=5, etf_limit=60)
        c = ctx(prices={"SPY": 100.0, "AAA": 100.0}, is_etf=lambda s: s == "SPY")
        assert r.check(order("SPY", qty=500), c).verdict == Verdict.APPROVE
        assert r.check(order("AAA", qty=500), c).verdict == Verdict.RESIZE

    def test_no_etf_limit_means_same_cap_for_etfs(self):
        c = ctx(prices={"SPY": 100.0}, is_etf=lambda s: True)
        d = rule("max_position_pct", limit=5).check(order("SPY", qty=500), c)
        assert d.new_qty == 50


class TestExposure:
    def test_trims_to_gross_limit(self):
        c = ctx(cash=10_000, positions={"BBB": (900, 100.0)}, prices={"AAA": 100.0, "BBB": 100.0})
        d = rule("max_gross_exposure_pct", limit=100).check(order(qty=200), c)
        assert d.verdict == Verdict.RESIZE and d.new_qty == 100

    def test_pending_orders_count(self):
        c = ctx(prices={"AAA": 100.0, "BBB": 100.0})
        c.pending = [order("BBB", qty=990)]
        d = rule("max_gross_exposure_pct", limit=100).check(order(qty=20), c)
        assert d.new_qty == 10

    def test_risk_reducing_sell_allowed_even_when_over(self):
        c = ctx(cash=-50_000, positions={"AAA": (2000, 100.0)})
        assert (
            rule("max_gross_exposure_pct", limit=100).check(order(side=Side.SELL, qty=100), c).verdict
            == Verdict.APPROVE
        )


class TestLossHalts:
    def test_daily_halt_trips_at_limit(self):
        c = ctx(cash=98_000, sod=100_000)
        d = rule("daily_loss_halt_pct", limit=2).check(order(), c)
        assert d.verdict == Verdict.REJECT and "daily loss" in d.reason

    def test_daily_halt_blocks_sells_too(self):
        c = ctx(cash=97_000, sod=100_000)
        assert rule("daily_loss_halt_pct", limit=2).check(order(side=Side.SELL), c).verdict == Verdict.REJECT

    def test_daily_ok_below_limit(self):
        c = ctx(cash=98_500, sod=100_000)
        assert rule("daily_loss_halt_pct", limit=2).check(order(), c).verdict == Verdict.APPROVE

    def test_unknown_baseline_fails_safe(self):
        c = ctx(sod=0)
        assert rule("daily_loss_halt_pct", limit=2).check(order(), c).verdict == Verdict.REJECT

    def test_weekly_halt(self):
        c = ctx(cash=94_000, sow=100_000, sod=94_000)
        assert rule("weekly_loss_halt_pct", limit=5).check(order(), c).verdict == Verdict.REJECT
        c = ctx(cash=96_000, sow=100_000)
        assert rule("weekly_loss_halt_pct", limit=5).check(order(), c).verdict == Verdict.APPROVE


class TestOrderCount:
    def test_limit_includes_pending(self):
        c = ctx(orders_today=23)
        c.pending = [order("X"), order("Y")]
        assert rule("max_orders_per_day", limit=25).check(order(), c).verdict == Verdict.REJECT

    def test_under_limit(self):
        assert rule("max_orders_per_day", limit=25).check(order(), ctx(orders_today=24)).verdict == Verdict.APPROVE


class TestLongOnlyNoMargin:
    def test_no_short_from_flat(self):
        assert rule("long_only").check(order(side=Side.SELL), ctx()).verdict == Verdict.REJECT

    def test_sell_trimmed_to_position(self):
        c = ctx(positions={"AAA": (5, 100.0)})
        d = rule("long_only").check(order(side=Side.SELL, qty=8), c)
        assert d.verdict == Verdict.RESIZE and d.new_qty == 5

    def test_short_allowed_when_enabled(self):
        assert rule("long_only").check(order(side=Side.SELL), ctx(allow_short=True)).verdict == Verdict.APPROVE

    def test_no_margin_trims_to_cash(self):
        d = rule("no_margin").check(order(qty=2000), ctx(cash=50_000))
        assert d.verdict == Verdict.RESIZE and d.new_qty == 500

    def test_no_margin_uses_pending_sells(self):
        c = ctx(cash=0, positions={"BBB": (100, 100.0)}, prices={"AAA": 100.0, "BBB": 100.0})
        c.pending = [order("BBB", Side.SELL, 100)]
        assert rule("no_margin").check(order(qty=100), c).verdict == Verdict.APPROVE


class TestManager:
    def test_mandatory_rules_added(self):
        names = [r.name for r in RiskManager([]).rules]
        assert "long_only" in names and "no_margin" in names

    def test_chain_resizes_then_approves(self):
        m = RiskManager([rule("max_position_pct", limit=5)])
        out = m.review([order(qty=80)], ctx())
        assert len(out.approved) == 1 and out.approved[0].qty == 50
        assert "trimmed" in out.approved[0].reason

    def test_missing_price_rejected(self):
        out = RiskManager([]).review([order("ZZZ")], ctx())
        assert out.rejected[0][1].rule == "price_check"

    def test_second_order_sees_first(self):
        m = RiskManager([rule("max_orders_per_day", limit=1)])
        out = m.review([order("AAA"), order("AAA", qty=1)], ctx())
        assert len(out.approved) == 1 and len(out.rejected) == 1

    def test_halt_reported(self):
        m = RiskManager([rule("daily_loss_halt_pct", limit=2)])
        out = m.review([order()], ctx(cash=90_000, sod=100_000))
        assert out.halted_by == {"daily_loss_halt_pct"}

    def test_bad_limit_rejected_at_config_time(self):
        with pytest.raises(ValueError):
            rule("max_position_pct", limit=-1)


@given(
    cash=st.floats(1_000, 1e6),
    held=st.integers(0, 2000),
    px=st.floats(1, 1000),
    qty=st.integers(1, 100_000),
    limit=st.floats(0.5, 50),
)
def test_property_position_cap_never_exceeded(cash, held, px, qty, limit):
    c = ctx(cash=cash, positions={"AAA": (held, px)} if held else {}, prices={"AAA": px})
    m = RiskManager([rule("max_position_pct", limit=limit), rule("max_gross_exposure_pct", limit=100)])
    out = m.review([order(qty=float(qty))], c)
    for o in out.approved:
        new_value = (held + o.qty) * px
        assert new_value <= max(c.equity * limit / 100, held * px) + 1e-6
        assert o.qty * px <= cash + 1e-6  # no margin
