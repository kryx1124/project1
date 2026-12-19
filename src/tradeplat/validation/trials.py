"""Trial registry: every backtest variant the validation engine runs is logged here.

It feeds the deflated Sharpe ratio (multiple-testing correction) and guards the
lockbox, which may be opened only once per strategy version.
"""

from __future__ import annotations

import hashlib
import inspect
import json
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import Column, DateTime, Float, Integer, MetaData, String, Table, Text, func, insert, select
from sqlalchemy.engine import Engine

metadata = MetaData()

trials_t = Table(
    "trials",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("strategy", String(64), nullable=False, index=True),
    Column("version", String(16), nullable=False),
    Column("params", Text, nullable=False),
    Column("universe", Text, nullable=False),
    Column("kind", String(32), nullable=False),
    Column("start", String(10), nullable=False),
    Column("end", String(10), nullable=False),
    Column("sharpe_daily", Float, nullable=False),
    Column("n_obs", Integer, nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False),
)

lockbox_t = Table(
    "lockbox_openings",
    metadata,
    Column("strategy", String(64), primary_key=True),
    Column("version", String(16), primary_key=True),
    Column("opened_at", DateTime(timezone=True), nullable=False),
    Column("result", Text, nullable=False),
)


def strategy_version(strategy_cls: type, params: dict[str, Any], universe: list[str]) -> str:
    """Hash of the strategy's code + params + universe. Any change = a new version."""
    try:
        src = inspect.getsource(strategy_cls)
    except (OSError, TypeError):
        src = strategy_cls.__qualname__
    blob = json.dumps({"src": src, "params": params, "universe": universe}, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


class TrialRegistry:
    def __init__(self, engine: Engine):
        self.engine = engine
        metadata.create_all(engine)

    def record(
        self,
        strategy: str,
        version: str,
        params: dict[str, Any],
        universe: list[str],
        kind: str,
        start: str,
        end: str,
        sharpe_daily: float,
        n_obs: int,
    ) -> None:
        with self.engine.begin() as c:
            c.execute(
                insert(trials_t).values(
                    strategy=strategy,
                    version=version,
                    params=json.dumps(params, sort_keys=True, default=str),
                    universe=",".join(universe),
                    kind=kind,
                    start=start,
                    end=end,
                    sharpe_daily=sharpe_daily,
                    n_obs=n_obs,
                    created_at=datetime.now(UTC),
                )
            )

    def distinct_trials(self, strategy: str) -> int:
        """Distinct (params, universe) variants ever tried for this strategy, in any version."""
        with self.engine.connect() as c:
            q = select(func.count()).select_from(
                select(trials_t.c.params, trials_t.c.universe)
                .where(trials_t.c.strategy == strategy)
                .distinct()
                .subquery()
            )
            return int(c.execute(q).scalar() or 0)

    def trial_sharpes(self, strategy: str, kind: str = "grid") -> list[float]:
        with self.engine.connect() as c:
            rows = c.execute(
                select(trials_t.c.sharpe_daily).where(trials_t.c.strategy == strategy, trials_t.c.kind == kind)
            )
            return [float(r[0]) for r in rows]

    # ---------------------------------------------------------------- lockbox
    def lockbox_result(self, strategy: str, version: str) -> dict[str, Any] | None:
        with self.engine.connect() as c:
            row = (
                c.execute(select(lockbox_t).where(lockbox_t.c.strategy == strategy, lockbox_t.c.version == version))
                .mappings()
                .first()
            )
        if row is None:
            return None
        return {"opened_at": str(row["opened_at"]), **json.loads(row["result"])}

    def open_lockbox(self, strategy: str, version: str, result: dict[str, Any]) -> None:
        with self.engine.begin() as c:
            c.execute(
                insert(lockbox_t).values(
                    strategy=strategy,
                    version=version,
                    opened_at=datetime.now(UTC),
                    result=json.dumps(result, default=float),
                )
            )
