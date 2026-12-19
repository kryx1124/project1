"""SQLite cache for daily series, keyed by (provider, symbol).

Adjusted prices get restated whenever a dividend or split happens, so the cache
never stitches old and new downloads together: if a request isn't fully covered
it re-downloads the whole union range and replaces the stored series.
"""

from __future__ import annotations

from datetime import UTC, date, datetime

import pandas as pd
from sqlalchemy import Column, Date, DateTime, Float, MetaData, String, Table, delete, insert, select
from sqlalchemy.engine import Engine

from tradeplat.core.models import BAR_COLUMNS, BarFrame
from tradeplat.data.normalize import clip, empty_bars

metadata = MetaData()

bars_t = Table(
    "daily_bars",
    metadata,
    Column("provider", String(32), primary_key=True),
    Column("symbol", String(32), primary_key=True),
    Column("date", Date, primary_key=True),
    *(Column(c, Float, nullable=False) for c in BAR_COLUMNS),
)
coverage_t = Table(
    "daily_coverage",
    metadata,
    Column("provider", String(32), primary_key=True),
    Column("symbol", String(32), primary_key=True),
    Column("start", Date, nullable=False),
    Column("end", Date, nullable=False),
    Column("fetched_at", DateTime(timezone=True), nullable=False),
)


class BarCache:
    def __init__(self, engine: Engine):
        self.engine = engine
        metadata.create_all(engine)

    def coverage(self, provider: str, symbol: str) -> tuple[date, date, datetime] | None:
        with self.engine.connect() as c:
            row = (
                c.execute(select(coverage_t).where(coverage_t.c.provider == provider, coverage_t.c.symbol == symbol))
                .mappings()
                .first()
            )
        if row is None:
            return None
        return row["start"], row["end"], row["fetched_at"]

    def covers(self, provider: str, symbol: str, start: date, end: date, fresh_until: date) -> bool:
        cov = self.coverage(provider, symbol)
        if cov is None:
            return False
        c_start, c_end, fetched_at = cov
        if not (c_start <= start and end <= c_end):
            return False
        # If the range reaches recent days, require the download to be newer than those days.
        return end < fresh_until or fetched_at.date() > end

    def load(self, provider: str, symbol: str, start: date, end: date) -> BarFrame:
        with self.engine.connect() as c:
            rows = (
                c.execute(
                    select(bars_t)
                    .where(
                        bars_t.c.provider == provider,
                        bars_t.c.symbol == symbol,
                        bars_t.c.date >= start,
                        bars_t.c.date <= end,
                    )
                    .order_by(bars_t.c.date)
                )
                .mappings()
                .all()
            )
        if not rows:
            return empty_bars()
        df = pd.DataFrame(rows)
        df.index = pd.DatetimeIndex(pd.to_datetime(df["date"])).astype("datetime64[ns]").rename("date")
        return df[BAR_COLUMNS].astype(float)

    def replace(self, provider: str, symbol: str, df: BarFrame, start: date, end: date) -> None:
        rows = [
            {"provider": provider, "symbol": symbol, "date": ts.date(), **{k: float(r[k]) for k in BAR_COLUMNS}}
            for ts, r in clip(df, start, end).iterrows()
        ]
        with self.engine.begin() as c:
            c.execute(delete(bars_t).where(bars_t.c.provider == provider, bars_t.c.symbol == symbol))
            c.execute(delete(coverage_t).where(coverage_t.c.provider == provider, coverage_t.c.symbol == symbol))
            if rows:
                c.execute(insert(bars_t), rows)
            c.execute(
                insert(coverage_t).values(
                    provider=provider, symbol=symbol, start=start, end=end, fetched_at=datetime.now(UTC)
                )
            )
