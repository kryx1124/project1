"""Random-walk daily bars on the real NYSE calendar. For demos and tests without API keys."""

from __future__ import annotations

import zlib
from collections.abc import Sequence
from datetime import date

import numpy as np
import pandas as pd

from tradeplat.core.clock import sessions
from tradeplat.core.interfaces import DataProvider
from tradeplat.core.models import BarFrame
from tradeplat.core.registry import register_data
from tradeplat.data.normalize import clip


@register_data("synthetic")
class SyntheticData(DataProvider):
    """params: seed (int), annual_drift (float), annual_vol (float), start (first date of history)."""

    def daily_bars(self, symbols: Sequence[str], start: date, end: date) -> dict[str, BarFrame]:
        seed = int(self.params.get("seed", 7))
        drift = float(self.params.get("annual_drift", 0.07))
        vol = float(self.params.get("annual_vol", 0.18))
        origin = self.params.get("start", "1995-01-03")
        # Generated from a fixed origin so any slice is consistent across calls.
        idx = sessions(origin, end)
        mu, sigma = drift / 252, vol / np.sqrt(252)
        out: dict[str, BarFrame] = {}
        for sym in symbols:
            rng = np.random.default_rng(seed + zlib.crc32(sym.encode()))
            rets = rng.normal(mu - sigma**2 / 2, sigma, len(idx))
            close = 100 * np.exp(np.cumsum(rets))
            gap = rng.normal(0, sigma / 3, len(idx))
            open_ = np.concatenate([[100.0], close[:-1]]) * np.exp(gap)
            hi = np.maximum(open_, close) * np.exp(np.abs(rng.normal(0, sigma / 2, len(idx))))
            lo = np.minimum(open_, close) * np.exp(-np.abs(rng.normal(0, sigma / 2, len(idx))))
            volume = rng.integers(1_000_000, 50_000_000, len(idx)).astype(float)
            df = pd.DataFrame(
                {"open": open_, "high": hi, "low": lo, "close": close, "volume": volume},
                index=idx.rename("date"),
            )
            out[sym] = clip(df, start, end)
        return out
