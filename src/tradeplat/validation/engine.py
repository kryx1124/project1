"""Run the validation protocol for one strategy and produce a scorecard."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import structlog
from sqlalchemy import create_engine

from tradeplat.core import registry
from tradeplat.core.config import AppConfig, StrategySpecFull
from tradeplat.core.errors import TradePlatError
from tradeplat.data.market import MarketData
from tradeplat.validation.context import Status, StepResult, ValidationContext
from tradeplat.validation.trials import TrialRegistry, strategy_version

log = structlog.get_logger("validation")

REQUIRED = {Status.PASS, Status.FAIL}


@dataclass
class Scorecard:
    strategy: str
    title: str
    version: str
    params: dict[str, Any]
    universe: list[str]
    risk_applied: bool
    steps: list[StepResult]
    started: str
    seconds: float
    lockbox: dict[str, Any] | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def verdict(self) -> str:
        """PASS = eligible for paper trading. FAIL if any required step failed."""
        if any(s.status == Status.FAIL for s in self.steps):
            return "FAIL"
        if not any(s.status == Status.PASS for s in self.steps):
            return "INCOMPLETE"
        return "PASS"

    @property
    def failed(self) -> list[str]:
        return [s.step for s in self.steps if s.status == Status.FAIL]


class LockboxError(TradePlatError):
    pass


def _trials(cfg: AppConfig) -> TrialRegistry:
    url = cfg.storage.url
    if url.startswith("sqlite:///"):
        Path(url.removeprefix("sqlite:///")).parent.mkdir(parents=True, exist_ok=True)
    return TrialRegistry(create_engine(url))


def make_context(
    cfg: AppConfig,
    spec: StrategySpecFull,
    market: MarketData | None = None,
    apply_risk: bool = True,
    out_root: str | Path | None = None,
) -> ValidationContext:
    cls = registry.get("strategy", spec.name)
    params = {**cls.defaults, **spec.params}  # type: ignore[attr-defined]
    universe = list(spec.universe or cls.meta.universe)  # type: ignore[attr-defined]
    version = strategy_version(cls, params, universe)
    out = Path(out_root or Path(cfg.backtest.output_dir) / "scorecards") / f"{spec.name}_{version}"
    out.mkdir(parents=True, exist_ok=True)
    return ValidationContext(
        cfg=cfg,
        spec=spec,
        strategy_cls=cls,
        version=version,
        market=market or MarketData(cfg),
        trials=_trials(cfg),
        out_dir=out,
        apply_risk=apply_risk,
    )


def validate(ctx: ValidationContext, progress: Any = None) -> Scorecard:
    t0 = time.time()
    results: list[StepResult] = []
    for name in ctx.cfg.validation.steps:
        step = registry.create("validation", name)
        if progress:
            progress(f"  {name} ...")
        try:
            res = step.run(ctx)
        except TradePlatError:
            raise  # data / config problems stop the run: never score on bad inputs
        except Exception as e:  # a buggy step must not look like a pass
            log.exception("validation_step_crashed", step=name)
            res = StepResult(name, getattr(step, "title", name), Status.FAIL, f"step crashed: {e!r}")
        results.append(res)
        if progress:
            progress(f"    {res.status}: {res.reason}")
    sc = Scorecard(
        strategy=ctx.spec.name,
        title=ctx.strategy_cls.meta.title,  # type: ignore[attr-defined]
        version=ctx.version,
        params=ctx.base_params,
        universe=ctx.universe,
        risk_applied=ctx.apply_risk,
        steps=results,
        started=time.strftime("%Y-%m-%d %H:%M"),
        seconds=round(time.time() - t0, 1),
        lockbox=ctx.trials.lockbox_result(ctx.spec.name, ctx.version),
    )
    if ctx.data_report:
        sc.notes += ctx.data_report.lines()
    return sc


def open_lockbox(ctx: ValidationContext, scorecard: Scorecard, end: date | None = None) -> dict[str, Any]:
    """Run the lockbox period exactly once for this strategy version, only after a PASS."""
    existing = ctx.trials.lockbox_result(ctx.spec.name, ctx.version)
    if existing:
        raise LockboxError(
            f"lockbox for {ctx.spec.name} version {ctx.version} was already opened on "
            f"{existing['opened_at'][:10]}. It can't be re-run; change the strategy to get a new version."
        )
    if scorecard.verdict != "PASS":
        raise LockboxError(f"lockbox stays sealed: scorecard is {scorecard.verdict} (failed: {scorecard.failed})")
    lb = ctx.cfg.backtest.lockbox
    stop = min(lb.end, end or date.today() - timedelta(days=1))
    res = ctx.run(lb.start, stop, kind="lockbox")
    result = {"start": str(lb.start), "end": str(stop), "metrics": res.metrics}
    ctx.trials.open_lockbox(ctx.spec.name, ctx.version, result)
    scorecard.lockbox = ctx.trials.lockbox_result(ctx.spec.name, ctx.version)
    return result


def to_json(sc: Scorecard) -> dict[str, Any]:
    d = asdict(sc)
    d["verdict"] = sc.verdict
    return d


def write_scorecard(sc: Scorecard, out_dir: Path) -> Path:
    (out_dir / "scorecard.json").write_text(json.dumps(to_json(sc), indent=2, default=_json_default))
    icon: dict[str, str] = {}  # plain text (see _write_summary)
    md = [
        f"# Scorecard: {sc.title} (`{sc.strategy}`)",
        "",
        f"**Verdict: {sc.verdict}**" + (f" (failed: {', '.join(sc.failed)})" if sc.failed else ""),
        "",
        f"Version `{sc.version}` · params `{sc.params}` · universe {', '.join(sc.universe)} · "
        f"risk limits {'applied' if sc.risk_applied else 'OFF (research)'} · run {sc.started} ({sc.seconds}s)",
        "",
        "| # | Step | Result | Why |",
        "|---|---|---|---|",
    ]
    for i, s in enumerate(sc.steps, 1):
        md.append(f"| {i} | {s.title} | {icon.get(s.status, '')}{s.status} | {s.reason} |")
    md.append("")
    if sc.lockbox:
        m = sc.lockbox.get("metrics", {})
        md += [
            "## Lockbox",
            "",
            f"Opened {sc.lockbox['opened_at'][:10]} for {sc.lockbox['start']} to {sc.lockbox['end']}: "
            f"Sharpe {m.get('sharpe', 0):.2f}, CAGR {m.get('cagr', 0):.2%}, "
            f"max drawdown {m.get('max_drawdown', 0):.2%}, "
            f"{int(m.get('trades', 0))} trades.",
            "",
        ]
    else:
        md += ["## Lockbox", "", "Sealed. Open it once with `tp validate <strategy> --open-lockbox` after a PASS.", ""]
    for s in sc.steps:
        for a in s.artifacts:
            md += [f"![{s.step}]({a})", ""]
    if sc.notes:
        md += ["## Data", "", "```", *sc.notes, "```", ""]
    path = out_dir / "scorecard.md"
    path.write_text("\n".join(md), encoding="utf-8")
    _write_summary(out_dir.parent)
    return path


def _write_summary(root: Path) -> None:
    """reports/scorecards/SUMMARY.md: latest scorecard per strategy, one row each."""
    latest: dict[str, dict[str, Any]] = {}
    for f in sorted(root.glob("*/scorecard.json"), key=lambda p: p.stat().st_mtime):
        d = json.loads(f.read_text())
        latest[d["strategy"]] = {**d, "_dir": f.parent.name}
    steps: list[str] = []
    for d in latest.values():
        for s in d["steps"]:
            if s["step"] not in steps:
                steps.append(s["step"])
    # Plain words, not emoji: Windows PowerShell's Get-Content mangles UTF-8 symbols.
    short = {"PASS": "pass", "FAIL": "FAIL", "SKIP": "-", "INFO": "info", "PENDING": "pending"}
    lines = [
        "# Strategy scorecards",
        "",
        "| strategy | verdict | " + " | ".join(steps) + " | lockbox |",
        "|---|---|" + "---|" * len(steps) + "---|",
    ]
    for name, d in sorted(latest.items()):
        st = {s["step"]: short.get(s["status"], "?") for s in d["steps"]}
        lb = d.get("lockbox")
        lbs = f"{lb['metrics'].get('sharpe', 0):.2f} Sharpe" if lb else "sealed"
        lines.append(
            f"| [{name}]({d['_dir']}/scorecard.md) | **{d['verdict']}** | "
            + " | ".join(st.get(s, "") for s in steps)
            + f" | {lbs} |"
        )
    (root / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _json_default(o: Any) -> Any:
    if hasattr(o, "item"):
        return o.item()
    if isinstance(o, float | int):
        return o
    return str(o)
