"""Extend young ETFs back in time with an older proxy (usually a mutual fund).

Before the ETF's first bar we use the proxy's returns, scaled so the series
joins the ETF's first price exactly. Every splice is recorded and printed in
backtest reports, so nothing is hidden.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from tradeplat.core.models import BarFrame

# Defaults; override or extend under data.proxies in config.
DEFAULT_PROXIES: dict[str, str] = {
    "AGG": "VBMFX",  # Vanguard Total Bond Market Index (1986)
    "BND": "VBMFX",
    "IEF": "VFITX",  # Vanguard Intermediate-Term Treasury (1991)
    "TLT": "VUSTX",  # Vanguard Long-Term Treasury (1986)
    "EFA": "VGTSX",  # Vanguard Total International Stock Index (1996)
    "VEA": "VGTSX",
    "VNQ": "VGSIX",  # Vanguard REIT Index (1996)
    "VTI": "VTSMX",  # Vanguard Total Stock Market Index (1992)
    "EEM": "VEIEX",  # Vanguard Emerging Markets Index (1994)
}


@dataclass(frozen=True)
class Splice:
    symbol: str
    proxy: str
    proxy_start: pd.Timestamp
    etf_start: pd.Timestamp
    scale: float

    def describe(self) -> str:
        return (
            f"{self.symbol}: {self.proxy_start.date()}..{(self.etf_start - pd.Timedelta(days=1)).date()} "
            f"uses {self.proxy} (scaled x{self.scale:.4f})"
        )


def splice(symbol: str, etf: BarFrame, proxy_symbol: str, proxy: BarFrame) -> tuple[BarFrame, Splice | None]:
    if proxy.empty:
        return etf, None
    if etf.empty:
        return etf, None  # no anchor price; refuse to invent a level
    first = etf.index[0]
    before = proxy.loc[proxy.index < first]
    if before.empty:
        return etf, None
    anchor = proxy.loc[proxy.index <= first, "close"]
    scale = float(etf["close"].iloc[0] / anchor.iloc[-1])
    scaled = before.copy()
    for c in ("open", "high", "low", "close"):
        scaled[c] = scaled[c] * scale
    scaled["volume"] = 0.0
    out = pd.concat([scaled, etf]).sort_index()
    return out, Splice(symbol, proxy_symbol, before.index[0], first, scale)
