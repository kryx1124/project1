"""Dataset catalog: what each dataset is, where it can come from, and what it costs.

Strategies declare ``meta.datasets``; ``tp data needs`` cross-references this
catalog with the configured providers to show which strategies can run today
and which are blocked by data you'd have to buy.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Dataset:
    key: str
    description: str
    free_sources: tuple[str, ...]
    paid_sources: tuple[str, ...] = ()
    point_in_time: str = "yes"


CATALOG: dict[str, Dataset] = {
    d.key: d
    for d in [
        Dataset(
            "equity_daily",
            "Adjusted daily bars for US stocks/ETFs/mutual funds",
            ("tiingo", "alpaca (2016+)", "yfinance (research only)"),
            ("Norgate", "Sharadar"),
            "prices yes; survivorship depends on universe",
        ),
        Dataset("equity_intraday", "1-5 minute bars", ("alpaca (IEX, 2016+)",), ("Alpaca SIP", "Polygon")),
        Dataset(
            "macro",
            "Rates, yields, Fed balance sheet (FRED)",
            ("fred",),
            (),
            "latest revision; fine for market rates, not for revised series",
        ),
        Dataset("factors", "Fama-French factors, 1926+", ("ken french library",)),
        Dataset("vix", "VIX, VIX3M, VIX9D, VVIX index history", ("cboe",)),
        Dataset("vix_futures", "VIX futures curve", (), ("CBOE DataShop", "Norgate")),
        Dataset("filings", "SEC filings incl. Form 4 insider trades", ("sec edgar",)),
        Dataset("constituents_pit", "Point-in-time index membership incl. delisted names", (), ("Norgate", "Sharadar")),
        Dataset("fundamentals_pit", "Point-in-time fundamentals by filing date", (), ("Sharadar",)),
        Dataset(
            "earnings_calendar",
            "Earnings dates (+ estimates/surprises if paid)",
            ("sec edgar 8-K dates (dates only)",),
            ("Sharadar", "Zacks", "Polygon"),
        ),
        Dataset(
            "option_chains",
            "Historical option chains with bid/ask, IV, greeks, OI",
            ("alpaca (Feb 2024+, indicative)",),
            ("ORATS", "ThetaData", "CBOE DataShop", "OptionsDX", "Polygon"),
        ),
    ]
}


def is_free(key: str) -> bool:
    return bool(CATALOG[key].free_sources)
