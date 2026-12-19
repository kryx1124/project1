"""Write a backtest report folder: summary.md/json, equity curve, trade log, rejections."""

from __future__ import annotations

import json
import math
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import pandas as pd

from tradeplat.backtest.runner import BacktestResult

PCT = {"total_return", "cagr", "volatility", "max_drawdown", "win_rate", "avg_exposure", "cvar_5"}
ROWS = [
    "cagr",
    "total_return",
    "volatility",
    "sharpe",
    "sortino",
    "calmar",
    "max_drawdown",
    "max_drawdown_days",
    "cvar_5",
    "skew",
    "trades",
    "open_trades",
    "win_rate",
    "profit_factor",
    "avg_win",
    "avg_loss",
    "avg_bars_held",
    "avg_exposure",
    "turnover_per_year",
    "costs",
    "beta",
    "corr",
]


def _fmt(k: str, v: float | None) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "–"
    if isinstance(v, float) and math.isinf(v):
        return "∞"
    if k in PCT:
        return f"{v:.2%}"
    if k in {"trades", "open_trades", "max_drawdown_days"}:
        return f"{v:,.0f}"
    if k in {"avg_win", "avg_loss", "costs"}:
        return f"${v:,.0f}"
    return f"{v:.2f}"


def comparison_table(results: list[BacktestResult]) -> str:
    head = "| metric | " + " | ".join(r.name for r in results) + " |"
    sep = "|---|" + "---|" * len(results)
    lines = [head, sep]
    for k in ROWS:
        if not any(k in r.metrics for r in results):
            continue
        lines.append(f"| {k} | " + " | ".join(_fmt(k, r.metrics.get(k)) for r in results) + " |")
    return "\n".join(lines)


def write_report(
    main: BacktestResult, benchmarks: list[BacktestResult], out_root: str | Path, notes: list[str] | None = None
) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = Path(out_root) / f"{main.name}_{main.start}_{main.end}_{stamp}"
    out.mkdir(parents=True, exist_ok=True)

    main.equity.to_csv(out / "equity.csv", header=True)
    pd.DataFrame([asdict(f) for f in main.fills]).to_csv(out / "fills.csv", index=False)
    pd.DataFrame([{**asdict(t), "return": t.ret} for t in main.trades]).to_csv(out / "trades.csv", index=False)
    pd.DataFrame(
        [
            {"date": d, "symbol": o.symbol, "side": str(o.side), "qty": o.qty, "rule": r.rule, "reason": r.reason}
            for d, o, r in main.rejected
        ]
    ).to_csv(out / "risk_rejections.csv", index=False)
    (out / "summary.json").write_text(
        json.dumps(
            {
                "name": main.name,
                "start": str(main.start),
                "end": str(main.end),
                "metrics": main.metrics,
                "benchmarks": {b.name: b.metrics for b in benchmarks},
            },
            indent=2,
            default=float,
        )
    )

    _plot(main, benchmarks, out / "equity.png")

    md = [
        f"# Backtest: {main.name}",
        "",
        f"Period: {main.start} → {main.end}",
        "",
        "Signals on the close, fills at the next open. Benchmarks run without risk limits.",
        "",
        comparison_table([main, *benchmarks]),
        "",
        "![equity](equity.png)",
        "",
    ]
    if main.rejected:
        by_rule = pd.Series([r.rule for _, _, r in main.rejected]).value_counts()
        md += ["## Risk manager", "", "Orders rejected by rule:", ""]
        md += [f"- {rule}: {n}" for rule, n in by_rule.items()] + [""]
    if main.cancelled:
        md += [f"Orders cancelled at fill time (no bar / no cash): {len(main.cancelled)}", ""]
    if main.data_report:
        md += ["## Data sources", "", "```", *main.data_report.lines(), "```", ""]
    if notes:
        md += ["## Notes", "", *[f"- {n}" for n in notes], ""]
    (out / "summary.md").write_text("\n".join(md))
    return out


def _plot(main: BacktestResult, benchmarks: list[BacktestResult], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    for r, style in [(main, {"lw": 1.8, "color": "#2563eb"})] + [
        (b, {"lw": 1.0, "color": c, "alpha": 0.8}) for b, c in zip(benchmarks, ["#6b7280", "#d97706"], strict=False)
    ]:
        ax1.plot(r.equity.index, r.equity.values, label=r.name, **style)
    ax1.set_yscale("log")
    ax1.set_ylabel("equity ($, log)")
    ax1.legend(frameon=False)
    ax1.grid(alpha=0.2)
    dd = main.equity / main.equity.cummax() - 1
    ax2.fill_between(dd.index, dd.values, 0, color="#dc2626", alpha=0.4)
    ax2.set_ylabel("drawdown")
    ax2.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
