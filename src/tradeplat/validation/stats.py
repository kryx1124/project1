"""Statistics used by the validation protocol."""

from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np
import pandas as pd

TRADING_DAYS = 252
EULER_GAMMA = 0.5772156649015329
_N = NormalDist()


def sharpe(returns: pd.Series, annualize: bool = True) -> float:
    r = returns.dropna()
    if len(r) < 2:
        return 0.0
    sd = float(r.std(ddof=1))
    if sd == 0 or not math.isfinite(sd):
        return 0.0
    s = float(r.mean()) / sd
    return s * math.sqrt(TRADING_DAYS) if annualize else s


def expected_max_sharpe(n_trials: int, sr_variance: float) -> float:
    """Expected maximum (non-annualized) Sharpe of ``n_trials`` skill-less strategies.

    Bailey & López de Prado (2014), "The Deflated Sharpe Ratio".
    """
    if n_trials <= 1 or sr_variance <= 0:
        return 0.0
    a = _N.inv_cdf(1 - 1 / n_trials)
    b = _N.inv_cdf(1 - 1 / (n_trials * math.e))
    return math.sqrt(sr_variance) * ((1 - EULER_GAMMA) * a + EULER_GAMMA * b)


def probabilistic_sharpe(returns: pd.Series, benchmark_sr: float = 0.0) -> float:
    """P(true Sharpe > benchmark_sr), both non-annualized, adjusting for skew and fat tails."""
    r = returns.dropna()
    t = len(r)
    if t < 3:
        return 0.0
    sr = sharpe(r, annualize=False)
    skew = float(r.skew())
    kurt = float(r.kurt()) + 3.0  # pandas gives excess kurtosis
    denom = 1 - skew * sr + (kurt - 1) / 4 * sr**2
    if denom <= 0 or not math.isfinite(denom):
        return 0.0
    z = (sr - benchmark_sr) * math.sqrt(t - 1) / math.sqrt(denom)
    return _N.cdf(z)


def deflated_sharpe(returns: pd.Series, n_trials: int, trial_sharpes: list[float]) -> tuple[float, float]:
    """(DSR probability, benchmark Sharpe it had to beat), non-annualized trial Sharpes in."""
    var = float(np.var(trial_sharpes, ddof=1)) if len(trial_sharpes) > 1 else 0.0
    sr0 = expected_max_sharpe(n_trials, var)
    return probabilistic_sharpe(returns, sr0), sr0


def max_drawdown(equity: np.ndarray) -> float:
    peak = np.maximum.accumulate(equity)
    return float((equity / peak - 1).min())
