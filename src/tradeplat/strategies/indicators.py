"""Small, dependency-free indicators. Each uses only data up to the last row."""

from __future__ import annotations

import pandas as pd


def sma(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n, min_periods=n).mean()


def rsi(s: pd.Series, n: int) -> pd.Series:
    """Wilder's RSI."""
    d = s.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    rs = up / dn
    out = 100 - 100 / (1 + rs)
    return out.where(dn != 0, 100.0)


def hold_state(entries: pd.Series, exits: pd.Series) -> pd.Series:
    """1 while in a position: enters on ``entries``, leaves on ``exits`` (exit wins on ties)."""
    sig = pd.Series(float("nan"), index=entries.index)
    sig[entries.fillna(False).astype(bool)] = 1.0
    sig[exits.fillna(False).astype(bool)] = 0.0
    return sig.ffill().fillna(0.0)


def month_end_closes(close: pd.Series) -> pd.Series:
    return close.groupby([close.index.year, close.index.month]).last()
