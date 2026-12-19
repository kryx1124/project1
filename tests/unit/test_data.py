from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from tests.conftest import make_bars
from tradeplat.core.config import AppConfig
from tradeplat.core.errors import ConfigError, DataError, DataGapError
from tradeplat.core.interfaces import DataProvider
from tradeplat.data.market import MarketData
from tradeplat.data.normalize import clean_daily, clip
from tradeplat.data.proxies import splice


class FakeProvider(DataProvider):
    name = "fake"

    def __init__(self, data, fail=False, research_only=False):
        super().__init__()
        self.data, self.fail, self.calls = data, fail, []
        type(self).research_only = research_only

    def daily_bars(self, symbols, start, end):
        self.calls.append((tuple(symbols), start, end))
        if self.fail:
            raise DataError("boom")
        return {s: clip(self.data[s], start, end) for s in symbols if s in self.data}


class FakeB(FakeProvider):
    name = "fakeb"


def _cfg(tmp_path, cache=False, mode="backtest", max_missing=0.5):
    return AppConfig.model_validate(
        {
            "mode": mode,
            "data": {"cache": cache, "max_missing_pct": max_missing, "proxies": {}},
            "storage": {"url": f"sqlite:///{tmp_path}/c.db"},
        }
    )


def test_clean_daily_rejects_bad_prices():
    df = make_bars([1, 2, 3])
    df.iloc[1, df.columns.get_loc("close")] = -1
    with pytest.raises(DataError, match="non-positive"):
        clean_daily(df, "X")


def test_clean_daily_converts_tz_to_session_dates():
    idx = pd.DatetimeIndex(["2024-01-02 05:00", "2024-01-03 05:00"], tz="UTC")
    df = pd.DataFrame({"open": [1, 1], "high": [1, 1], "low": [1, 1], "close": [1, 1], "volume": [0, 0]}, index=idx)
    out = clean_daily(df, "X")
    assert list(out.index) == [pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-03")]


def test_provider_chain_falls_back_and_reports(tmp_path):
    a = FakeProvider({}, fail=True)
    b = FakeB({"SPY": make_bars(range(100, 130))})
    md = MarketData(_cfg(tmp_path), providers={"equity_daily": [a, b]})
    bars, rep = md.daily(["SPY"], date(2020, 1, 1), date(2020, 2, 28))
    assert rep.provider_used == {"SPY": "fakeb"} and len(bars["SPY"]) == 30


def test_all_providers_fail_raises(tmp_path):
    md = MarketData(_cfg(tmp_path), providers={"equity_daily": [FakeProvider({}, fail=True)]})
    with pytest.raises(DataError, match="no provider"):
        md.daily(["SPY"], date(2020, 1, 1), date(2020, 2, 1))


def test_research_only_not_used_in_paper(tmp_path):
    md = MarketData(_cfg(tmp_path, mode="paper"), providers={"equity_daily": [FakeProvider({}, research_only=True)]})
    with pytest.raises(ConfigError, match="research-only"):
        md.chain("equity_daily")
    FakeProvider.research_only = False


def test_gap_detection(tmp_path):
    df = make_bars(range(100, 160)).drop(index=make_bars(range(100, 160)).index[[10, 20, 30]])
    md = MarketData(_cfg(tmp_path), providers={"equity_daily": [FakeProvider({"SPY": df})]})
    with pytest.raises(DataGapError, match="SPY"):
        md.daily(["SPY"], date(2020, 1, 1), date(2020, 3, 31))
    md2 = MarketData(_cfg(tmp_path, max_missing=10), providers={"equity_daily": [FakeProvider({"SPY": df})]})
    _, rep = md2.daily(["SPY"], date(2020, 1, 1), date(2020, 3, 31))
    assert rep.missing_pct["SPY"] == pytest.approx(5.0)


def test_cache_hits_and_extends(tmp_path):
    full = make_bars(range(100, 300), start="2019-01-02")
    p = FakeProvider({"SPY": full})
    md = MarketData(_cfg(tmp_path, cache=True), providers={"equity_daily": [p]})
    a, _ = md.daily(["SPY"], date(2019, 3, 1), date(2019, 6, 28))
    b, _ = md.daily(["SPY"], date(2019, 4, 1), date(2019, 5, 31))
    assert len(p.calls) == 1  # second request served from cache
    pd.testing.assert_frame_equal(b["SPY"], clip(a["SPY"], date(2019, 4, 1), date(2019, 5, 31)), check_freq=False)
    md.daily(["SPY"], date(2019, 1, 2), date(2019, 6, 28))
    assert len(p.calls) == 2 and p.calls[-1][1] == date(2019, 1, 2)  # refetched union range


def test_splice_joins_exactly():
    proxy = make_bars([10, 11, 12, 13, 14, 15], start="2020-01-02")
    etf = make_bars([140, 150], start=str(proxy.index[4].date()))
    out, sp = splice("AGG", etf, "VBMFX", proxy)
    assert sp is not None and sp.scale == pytest.approx(10.0)
    assert out["close"].tolist() == pytest.approx([100, 110, 120, 130, 140, 150])
    assert (out.loc[out.index < etf.index[0], "volume"] == 0).all()


def test_proxy_applied_in_market_data(tmp_path):
    proxy = make_bars(range(10, 70), start="2020-01-02")
    etf = make_bars(range(500, 520), start=str(proxy.index[40].date()))
    cfg = _cfg(tmp_path)
    cfg.data.proxies = {"AGG": "VBMFX"}
    md = MarketData(cfg, providers={"equity_daily": [FakeProvider({"AGG": etf, "VBMFX": proxy})]})
    md.proxies = {"AGG": "VBMFX"}
    bars, rep = md.daily(["AGG"], date(2020, 1, 1), date(2020, 4, 30))
    assert bars["AGG"].index[0] == proxy.index[0] and rep.splices[0].proxy == "VBMFX"
