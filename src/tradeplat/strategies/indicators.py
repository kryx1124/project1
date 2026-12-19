"""Small indicators. Everything here only looks at data up to the last element.

The ``*_np`` versions work on numpy arrays and are what the built-in strategies
use: a daily backtest calls a strategy ~5,000 times, so per-call speed matters.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# ----------------------------------------------------------------- pandas versions
def sma(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n, min_periods=n).mean()


def rsi(s: pd.Series, n: int) -> pd.Series:
    """Wilder's RSI."""
    return pd.Series(rsi_np(s.to_numpy(dtype=float), n), index=s.index)


def hold_state(entries: pd.Series, exits: pd.Series) -> pd.Series:
    """1 while in a position: enters on ``entries``, leaves on ``exits`` (exit wins on ties)."""
    return pd.Series(
        hold_state_np(entries.fillna(False).to_numpy(bool), exits.fillna(False).to_numpy(bool)), index=entries.index
    )


def month_end_closes(close: pd.Series) -> pd.Series:
    return close.groupby([close.index.year, close.index.month]).last()


# ----------------------------------------------------------------- numpy versions
def sma_np(x: np.ndarray, n: int) -> np.ndarray:
    """Simple moving average; NaN until n values are available."""
    out = np.full(len(x), np.nan)
    if len(x) >= n:
        c = np.cumsum(np.insert(x.astype(float), 0, 0.0))
        out[n - 1 :] = (c[n:] - c[:-n]) / n
    return out


def rsi_np(x: np.ndarray, n: int) -> np.ndarray:
    """Wilder's RSI (alpha = 1/n smoothing). NaN for the first n values."""
    out = np.full(len(x), np.nan)
    if len(x) <= n:
        return out
    d = np.diff(x.astype(float))
    up, dn = np.clip(d, 0, None), np.clip(-d, 0, None)
    au, ad = up[:n].mean(), dn[:n].mean()
    a = 1.0 / n
    for i in range(n, len(x)):
        if i > n:
            au = au + a * (up[i - 1] - au)
            ad = ad + a * (dn[i - 1] - ad)
        out[i] = 100.0 if ad == 0 else 100.0 - 100.0 / (1.0 + au / ad)
    return out


def hold_state_np(entries: np.ndarray, exits: np.ndarray) -> np.ndarray:
    state = np.zeros(len(entries))
    cur = 0.0
    for i in range(len(entries)):
        if exits[i]:
            cur = 0.0
        elif entries[i]:
            cur = 1.0
        state[i] = cur
    return state
