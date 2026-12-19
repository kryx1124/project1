from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from tradeplat.core import registry
from tradeplat.core.clock import sessions
from tradeplat.core.config import AppConfig
from tradeplat.core.interfaces import RiskContext
from tradeplat.core.models import Account, Position

registry.load_plugins()


def make_bars(closes, start="2020-01-02", open_offset=0.0) -> pd.DataFrame:
    """Bars on real NYSE sessions with the given closes; open = prev close + offset."""
    closes = np.asarray(closes, dtype=float)
    idx = sessions(start, pd.Timestamp(start) + pd.Timedelta(days=len(closes) * 2 + 10))[: len(closes)]
    opens = np.concatenate([[closes[0]], closes[:-1]]) + open_offset
    return pd.DataFrame(
        {
            "open": opens,
            "high": np.maximum(opens, closes) * 1.01,
            "low": np.minimum(opens, closes) * 0.99,
            "close": closes,
            "volume": 1e6,
        },
        index=idx.rename("date"),
    )


@pytest.fixture
def cfg(tmp_path) -> AppConfig:
    etf = tmp_path / "etfs.txt"
    etf.write_text("SPY\nAGG\n")
    return AppConfig.model_validate(
        {
            "mode": "backtest",
            "etf_file": str(etf),
            "data": {"providers": {"equity_daily": ["synthetic"]}, "cache": False},
            "risk": [{"max_position_pct": {"limit": 100}}, {"max_gross_exposure_pct": {"limit": 100}}],
            "execution": {"slippage": "none"},
            "backtest": {"initial_cash": 100000, "output_dir": str(tmp_path / "reports")},
            "storage": {"url": f"sqlite:///{tmp_path}/t.db"},
        }
    )


def ctx(cash=100_000.0, positions=None, prices=None, sod=None, sow=None, orders_today=0, **kw) -> RiskContext:
    positions = positions or {}
    acct = Account(cash=cash, positions={s: Position(s, q, p) for s, (q, p) in positions.items()})
    prices = prices or {"AAA": 100.0}
    eq = acct.equity(prices)
    return RiskContext(
        asof=pd.Timestamp("2020-01-02"),
        account=acct,
        prices=prices,
        start_of_day_equity=sod if sod is not None else eq,
        start_of_week_equity=sow if sow is not None else eq,
        orders_today=orders_today,
        **kw,
    )


D = date
