"""Provider parsing tests with recorded-shape responses (no network)."""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from tradeplat.core.errors import DataError
from tradeplat.data.normalize import clean_daily
from tradeplat.data.providers import tiingo

TIINGO_ROWS = [
    {
        "date": "2020-01-02T00:00:00.000Z",
        "close": 324.87,
        "high": 324.89,
        "low": 322.53,
        "open": 323.54,
        "volume": 59151200,
        "adjClose": 302.0,
        "adjHigh": 302.02,
        "adjLow": 299.83,
        "adjOpen": 300.76,
        "adjVolume": 59151200,
        "divCash": 0.0,
        "splitFactor": 1.0,
    },
    {
        "date": "2020-01-03T00:00:00.000Z",
        "close": 322.41,
        "high": 323.64,
        "low": 321.1,
        "open": 321.16,
        "volume": 77709700,
        "adjClose": 299.71,
        "adjHigh": 300.85,
        "adjLow": 298.49,
        "adjOpen": 298.55,
        "adjVolume": 77709700,
        "divCash": 0.0,
        "splitFactor": 1.0,
    },
]


class _Resp:
    def __init__(self, payload):
        self._p = payload

    def json(self):
        return self._p


def test_tiingo_uses_adjusted_columns(monkeypatch):
    monkeypatch.setenv("TIINGO_API_KEY", "test-key-123456")
    seen = {}

    def fake_get(url, params=None, headers=None, **kw):
        seen.update(url=url, params=params, headers=headers)
        return _Resp(TIINGO_ROWS)

    monkeypatch.setattr(tiingo.http, "get", fake_get)
    out = tiingo.TiingoData().daily_bars(["SPY"], date(2020, 1, 1), date(2020, 1, 3))
    df = out["SPY"]
    assert list(df.columns) == ["open", "high", "low", "close", "volume"]
    assert df["close"].tolist() == [302.0, 299.71]
    assert df["open"].iloc[0] == 300.76
    assert list(df.index) == [pd.Timestamp("2020-01-02"), pd.Timestamp("2020-01-03")]
    assert "/spy/" in seen["url"] and seen["headers"]["Authorization"] == "Token test-key-123456"


def test_tiingo_missing_adjusted_fields(monkeypatch):
    monkeypatch.setenv("TIINGO_API_KEY", "test-key-123456")
    rows = [{k: v for k, v in TIINGO_ROWS[0].items() if not k.startswith("adj")}]
    monkeypatch.setattr(tiingo.http, "get", lambda *a, **k: _Resp(rows))
    with pytest.raises(DataError, match="missing"):
        tiingo.TiingoData().daily_bars(["SPY"], date(2020, 1, 1), date(2020, 1, 3))


def test_duplicate_columns_rejected():
    df = pd.DataFrame(
        [[1, 1, 1, 1, 1, 2]],
        columns=["open", "high", "low", "close", "volume", "close"],
        index=pd.to_datetime(["2020-01-02"]),
    )
    with pytest.raises(DataError, match="duplicate"):
        clean_daily(df, "X")
