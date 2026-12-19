"""Performance metrics. Inputs: daily equity series and the fill list."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from tradeplat.core.models import Fill, Side

TRADING_DAYS = 252


@dataclass
class Trade:
    """A round trip: from flat to flat in one symbol."""

    symbol: str
    entry_date: pd.Timestamp
    exit_date: pd.Timestamp
    pnl: float
    cost: float  # capital deployed (sum of buy notional)
    bars_held: int
    open: bool = False  # still held at the end; P&L marked to the last close

    @property
    def ret(self) -> float:
        return self.pnl / self.cost if self.cost else 0.0


def round_trips(
    fills: list[Fill],
    sessions: pd.DatetimeIndex | None = None,
    marks: dict[str, float] | None = None,
    mark_date: pd.Timestamp | None = None,
) -> list[Trade]:
    """Closed round trips, plus (if ``marks`` is given) still-open positions marked to market."""
    open_: dict[str, dict] = {}
    out: list[Trade] = []
    for f in sorted(fills, key=lambda x: x.filled_at):
        st = open_.setdefault(f.symbol, {"qty": 0.0, "cash": 0.0, "cost": 0.0, "start": f.filled_at})
        if st["qty"] == 0:
            st.update(cash=0.0, cost=0.0, start=f.filled_at)
        signed = f.qty if f.side == Side.BUY else -f.qty
        st["qty"] += signed
        st["cash"] += -signed * f.price - f.commission
        if f.side == Side.BUY:
            st["cost"] += f.qty * f.price
        if abs(st["qty"]) < 1e-9:
            start, end = pd.Timestamp(st["start"]), pd.Timestamp(f.filled_at)
            held = int(((sessions >= start) & (sessions <= end)).sum()) if sessions is not None else (end - start).days
            out.append(Trade(f.symbol, start, end, st["cash"], st["cost"], held))
            st["qty"] = 0.0
    if marks is not None and mark_date is not None:
        for sym, st in open_.items():
            if abs(st["qty"]) > 1e-9 and sym in marks:
                start = pd.Timestamp(st["start"])
                held = (
                    int(((sessions >= start) & (sessions <= mark_date)).sum())
                    if sessions is not None
                    else (mark_date - start).days
                )
                out.append(Trade(sym, start, mark_date, st["cash"] + st["qty"] * marks[sym], st["cost"], held, True))
    return out


def _max_dd(eq: pd.Series) -> tuple[float, int]:
    peak = eq.cummax()
    dd = eq / peak - 1
    # longest stretch under water, in sessions
    under = (dd < 0).astype(int)
    longest = int(under.groupby((under == 0).cumsum()).sum().max()) if len(under) else 0
    return float(dd.min()) if len(dd) else 0.0, longest


def compute(
    equity: pd.Series,
    fills: list[Fill],
    exposure: pd.Series | None = None,
    benchmark: pd.Series | None = None,
    sessions: pd.DatetimeIndex | None = None,
    marks: dict[str, float] | None = None,
) -> dict[str, float]:
    eq = equity.dropna()
    if len(eq) < 2:
        return {"days": float(len(eq))}
    rets = eq.pct_change().dropna()
    years = max((eq.index[-1] - eq.index[0]).days / 365.25, 1e-9)
    total = eq.iloc[-1] / eq.iloc[0] - 1
    cagr = (eq.iloc[-1] / eq.iloc[0]) ** (1 / years) - 1 if eq.iloc[-1] > 0 else -1.0
    vol = float(rets.std(ddof=1) * math.sqrt(TRADING_DAYS))
    mean = float(rets.mean() * TRADING_DAYS)
    downside = rets[rets < 0]
    dvol = float(np.sqrt((downside**2).mean()) * math.sqrt(TRADING_DAYS)) if len(downside) else 0.0
    mdd, dd_len = _max_dd(eq)
    trades = round_trips(fills, sessions, marks, eq.index[-1] if marks is not None else None)
    wins = [t for t in trades if t.pnl > 0]
    losses = [t for t in trades if t.pnl <= 0]
    gross_win = sum(t.pnl for t in wins)
    gross_loss = -sum(t.pnl for t in losses)
    turnover = sum(f.qty * f.price for f in fills) / float(eq.mean()) / years if fills else 0.0
    q5 = rets.quantile(0.05)
    m: dict[str, float] = {
        "start_equity": float(eq.iloc[0]),
        "end_equity": float(eq.iloc[-1]),
        "total_return": float(total),
        "cagr": float(cagr),
        "volatility": vol,
        "sharpe": mean / vol if vol > 0 else 0.0,
        "sortino": mean / dvol if dvol > 0 else 0.0,
        "max_drawdown": mdd,
        "max_drawdown_days": float(dd_len),
        "calmar": float(cagr / abs(mdd)) if mdd < 0 else 0.0,
        "cvar_5": float(rets[rets <= q5].mean()) if len(rets) else 0.0,
        "skew": float(rets.skew()) if len(rets) > 2 else 0.0,
        "trades": float(len(trades)),
        "open_trades": float(sum(t.open for t in trades)),
        "win_rate": len(wins) / len(trades) if trades else 0.0,
        "profit_factor": gross_win / gross_loss if gross_loss > 0 else (math.inf if gross_win > 0 else 0.0),
        "avg_win": gross_win / len(wins) if wins else 0.0,
        "avg_loss": -gross_loss / len(losses) if losses else 0.0,
        "avg_bars_held": float(np.mean([t.bars_held for t in trades])) if trades else 0.0,
        "turnover_per_year": float(turnover),
        "costs": float(sum(f.commission for f in fills)),
        "years": float(years),
    }
    if exposure is not None and len(exposure):
        m["avg_exposure"] = float(exposure.mean())
    if benchmark is not None:
        b = benchmark.reindex(eq.index).ffill().pct_change().dropna()
        r, b = rets.align(b, join="inner")
        if len(r) > 2 and b.var() > 0:
            m["beta"] = float(r.cov(b) / b.var())
            m["corr"] = float(r.corr(b))
    return m
