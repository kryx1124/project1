from __future__ import annotations

import sys
import textwrap
from datetime import date

import pandas as pd
import pytest

from tests.conftest import make_bars
from tradeplat.core import registry
from tradeplat.core.clock import is_session, session_open_close, sessions
from tradeplat.core.config import AppConfig, Secrets, check_live_gate, load_config
from tradeplat.core.errors import ConfigError
from tradeplat.core.interfaces import DataView
from tradeplat.core.models import Account, Position, Side
from tradeplat.execution.order_ids import make_client_order_id
from tradeplat.portfolio.rebalancer import build_orders


class TestRegistry:
    def test_unknown_lists_known(self):
        with pytest.raises(ConfigError, match="Known: .*rsi2_pullback"):
            registry.get("strategy", "nope")

    def test_bad_params_are_config_errors(self):
        with pytest.raises(ConfigError, match="unknown params"):
            registry.create("strategy", "rsi2_pullback", entyr=5)

    def test_user_plugin_module(self, tmp_path, monkeypatch):
        (tmp_path / "my_plugins.py").write_text(
            textwrap.dedent("""
            from tradeplat.core.interfaces import Strategy
            from tradeplat.core.models import StrategyMeta, Horizon
            from tradeplat.core.registry import register_strategy

            @register_strategy("my_test_strategy")
            class Mine(Strategy):
                meta = StrategyMeta(id="X1", title="mine", family="original",
                                    horizon=Horizon.SWING, universe=("SPY",))
                defaults = {"k": 1}
                def target_weights(self, data):
                    return {"SPY": 0.5}
        """)
        )
        monkeypatch.syspath_prepend(str(tmp_path))
        registry.load_plugins(["my_plugins"])
        s = registry.create("strategy", "my_test_strategy", k=3)
        assert s.params == {"k": 3} and s.universe == ["SPY"]
        sys.modules.pop("my_plugins", None)


class TestConfig:
    def test_default_config_loads(self):
        cfg = load_config("config/default.yaml")
        cfg.validate_plugins()
        assert cfg.mode == "paper"
        assert [r.name for r in cfg.risk][:2] == ["max_position_pct", "max_gross_exposure_pct"]
        assert "SPY" in cfg.etfs()

    def test_overlapping_splits_rejected(self):
        with pytest.raises(ValueError, match="overlap"):
            AppConfig.model_validate(
                {
                    "backtest": {
                        "in_sample": {"start": "2000-01-01", "end": "2016-01-01"},
                        "validation": {"start": "2015-01-01", "end": "2020-12-31"},
                    }
                }
            )

    def test_allocations_over_one(self):
        with pytest.raises(ValueError, match="allocations"):
            AppConfig.model_validate(
                {"strategies": [{"name": "a", "allocation": 0.7}, {"name": "b", "allocation": 0.7}]}
            )

    def test_unknown_key_rejected(self):
        with pytest.raises(ValueError):
            AppConfig.model_validate({"risk_limits": []})

    def test_options_flag_refused(self):
        with pytest.raises(ValueError, match="options"):
            AppConfig.model_validate({"execution": {"allow_options": True}})


class TestLiveGate:
    def test_paper_needs_nothing(self):
        check_live_gate(AppConfig(), Secrets(_env_file=None), False)

    def test_live_refused_without_everything(self):
        cfg = AppConfig(mode="live")
        with pytest.raises(ConfigError, match="LIVE MODE REFUSED"):
            check_live_gate(cfg, Secrets(_env_file=None), True)
        s = Secrets(_env_file=None, alpaca_live_api_key="L1" * 8, alpaca_live_secret_key="S" * 16)
        with pytest.raises(ConfigError, match="i-understand-live"):
            check_live_gate(cfg, s, False)
        check_live_gate(cfg, s, True)

    def test_live_key_must_differ_from_paper(self):
        s = Secrets(
            _env_file=None, alpaca_live_api_key="K" * 16, alpaca_live_secret_key="S" * 16, alpaca_paper_api_key="K" * 16
        )
        with pytest.raises(ConfigError, match="different"):
            check_live_gate(AppConfig(mode="live"), s, True)


class TestCalendar:
    def test_known_closures(self):
        assert not is_session(date(2001, 9, 11))
        assert not is_session(date(2012, 10, 29))  # Hurricane Sandy
        assert not is_session(date(2024, 12, 25))
        assert is_session(date(2024, 12, 24))

    def test_early_close(self):
        _, close = session_open_close(date(2024, 11, 29))
        assert close.tz_convert("America/New_York").hour == 13

    def test_sessions_are_naive_dates(self):
        s = sessions("2024-01-01", "2024-01-10")
        assert s.tz is None and s[0] == pd.Timestamp("2024-01-02")


class TestDataView:
    def test_hides_future(self):
        bars = {"A": make_bars(range(1, 21))}
        asof = bars["A"].index[9]
        v = DataView(bars, asof)
        assert v.bars("A").index[-1] == asof
        assert len(v.bars("A")) == 10
        assert v.last_price("A") == 10.0

    def test_copy_cannot_mutate_source(self):
        bars = {"A": make_bars(range(1, 21))}
        v = DataView(bars, bars["A"].index[5])
        df = v.bars("A")
        df["close"] = 0.0
        assert bars["A"]["close"].iloc[0] == 1.0

    def test_month_helpers(self):
        s = sessions("2024-01-01", "2024-03-31")
        bars = {"A": make_bars(range(1, len(s) + 1), start="2024-01-02")}
        jan31 = pd.Timestamp("2024-01-31")
        assert DataView(bars, jan31, sessions=s).is_last_session_of_month()
        assert DataView(bars, pd.Timestamp("2024-02-01"), sessions=s).is_first_session_of_month()
        assert not DataView(bars, pd.Timestamp("2024-02-02"), sessions=s).is_first_session_of_month()


class TestRebalancer:
    def test_sells_first_and_sizes(self):
        acct = Account(cash=50_000, positions={"B": Position("B", 500, 100.0)})
        orders = build_orders({"A": 0.5}, acct, {"A": 100.0, "B": 100.0}, pd.Timestamp("2020-01-02"))
        assert [(o.symbol, o.side, o.qty) for o in orders] == [("B", Side.SELL, 500), ("A", Side.BUY, 500)]

    def test_small_drift_skipped(self):
        acct = Account(cash=50_500, positions={"A": Position("A", 495, 100.0)})
        assert build_orders({"A": 0.5}, acct, {"A": 100.0}, pd.Timestamp("2020-01-02"), min_trade_pct=1) == []

    def test_full_exit_even_if_tiny(self):
        acct = Account(cash=99_900, positions={"A": Position("A", 1, 100.0)})
        orders = build_orders({}, acct, {"A": 100.0}, pd.Timestamp("2020-01-02"), min_trade_pct=1)
        assert orders[0].side == Side.SELL and orders[0].qty == 1

    def test_no_price_no_trade(self):
        assert build_orders({"A": 0.5}, Account(cash=1e5), {}, pd.Timestamp("2020-01-02")) == []


def test_client_order_id_deterministic():
    t = pd.Timestamp("2020-01-02")
    a = make_client_order_id(t, "SPY", "buy", 10)
    assert a == make_client_order_id(t, "SPY", "buy", 10)
    assert a != make_client_order_id(t, "SPY", "buy", 11)
    assert len(a) <= 128
