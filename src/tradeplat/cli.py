"""Command line: ``tp <command>``. Run ``tp --help``."""

from __future__ import annotations

import argparse
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import yaml

from tradeplat.core import registry
from tradeplat.core.config import AppConfig, Secrets, StrategySpecFull, load_config
from tradeplat.core.errors import TradePlatError

DEFAULT_CONFIG = "config/default.yaml"


def _parse_params(items: list[str] | None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for it in items or []:
        if "=" not in it:
            raise SystemExit(f"--param needs key=value, got '{it}'")
        k, v = it.split("=", 1)
        out[k] = yaml.safe_load(v)
    return out


def _load(args: argparse.Namespace) -> AppConfig:
    from tradeplat.monitoring import logging as tlog

    cfg = load_config(args.config)
    tlog.configure(console_level="DEBUG" if getattr(args, "verbose", False) else "WARNING")
    tlog.register_secrets(Secrets().all_values())
    registry.load_plugins(cfg.plugins)
    return cfg


def _period(cfg: AppConfig, args: argparse.Namespace) -> tuple[date, date]:
    bt = cfg.backtest
    if args.start or args.end:
        start = date.fromisoformat(args.start) if args.start else bt.in_sample.start
        end = date.fromisoformat(args.end) if args.end else min(date.today(), bt.lockbox.start - timedelta(days=1))
    else:
        rng = {"in_sample": bt.in_sample, "validation": bt.validation}[args.period]
        start, end = rng.start, rng.end
    if end >= bt.lockbox.start and not args.demo:
        raise TradePlatError(
            f"{end} reaches the lockbox period (from {bt.lockbox.start}). The lockbox is reserved "
            "for the validation engine and is opened once per strategy version. Pick an earlier --end."
        )
    return start, end


def cmd_config_check(args: argparse.Namespace) -> int:
    cfg = _load(args)
    cfg.validate_plugins()
    print(f"OK: {args.config} (mode={cfg.mode})")
    print("data providers:", {k: [p.name for p in v] for k, v in cfg.data.providers.items()})
    print("risk rules:", [f"{r.name}{r.params}" for r in cfg.risk])
    s = Secrets()
    for k in ("alpaca_paper_api_key", "tiingo_api_key", "fred_api_key", "discord_webhook_url", "alpaca_live_api_key"):
        print(f"  {k.upper():24s} {'set' if getattr(s, k) else 'not set'}")
    return 0


def cmd_plugins(args: argparse.Namespace) -> int:
    _load(args)
    for kind, names in registry.available().items():
        print(f"{kind:11s} {', '.join(names)}")
    return 0


def cmd_strategies(args: argparse.Namespace) -> int:
    _load(args)
    for name in registry.available()["strategy"]:
        cls: Any = registry.get("strategy", name)
        m = cls.meta
        print(
            f"{m.id:>4}  {name:24s} [{m.horizon}] {m.title}  universe={','.join(m.universe)}  "
            f"data={','.join(m.datasets)}  defaults={cls.defaults}"
        )
    return 0


def cmd_data_needs(args: argparse.Namespace) -> int:
    from tradeplat.data.datasets import CATALOG

    cfg = _load(args)
    print("dataset              configured  free sources / paid options")
    for k, d in CATALOG.items():
        conf = ",".join(p.name for p in cfg.data.providers.get(k, [])) or "-"
        print(
            f"  {k:19s} {conf:11s} free: {', '.join(d.free_sources) or 'none'}"
            f" | paid: {', '.join(d.paid_sources) or '-'}"
        )
    print("\nstrategy readiness:")
    for name in registry.available()["strategy"]:
        m = registry.get("strategy", name).meta  # type: ignore[attr-defined]
        missing = [ds for ds in m.datasets if ds not in cfg.data.providers]
        print(f"  {m.id:>4} {name:24s} {'READY' if not missing else 'BLOCKED by ' + ', '.join(missing)}")
    return 0


def cmd_data_fetch(args: argparse.Namespace) -> int:
    from tradeplat.data.market import MarketData

    cfg = _load(args)
    md = MarketData(cfg)
    end = date.fromisoformat(args.end) if args.end else date.today() - timedelta(days=1)
    bars, rep = md.daily([s.upper() for s in args.symbols], date.fromisoformat(args.start), end, dataset=args.dataset)
    for s, df in bars.items():
        print(f"{s}: {len(df)} bars {df.index[0].date()} .. {df.index[-1].date()}")
    print("\n".join(rep.lines()))
    return 0


def cmd_backtest(args: argparse.Namespace) -> int:
    from tradeplat.backtest.report import comparison_table, write_report
    from tradeplat.backtest.runner import run_backtest
    from tradeplat.data.market import MarketData

    cfg = _load(args)
    if args.demo:
        from tradeplat.core.config import PluginSpec

        cfg.data.providers["equity_daily"] = [PluginSpec(name="synthetic")]
        cfg.data.cache = False
    start, end = _period(cfg, args)
    md = MarketData(cfg)
    spec = StrategySpecFull(
        name=args.strategy,
        params=_parse_params(args.param),
        universe=[s.upper() for s in args.universe.split(",")] if args.universe else None,
    )
    print(f"Backtesting {spec.name} {start} → {end} ...", flush=True)
    main = run_backtest(cfg, [spec], start, end, market=md, apply_risk=not args.no_risk)
    benches = []
    for b in cfg.backtest.benchmarks:
        if b == spec.name:
            continue
        benches.append(
            run_backtest(cfg, [StrategySpecFull(name=b)], start, end, market=md, apply_risk=False, name=f"{b} (bench)")
        )
    notes = ["DEMO: synthetic random-walk data, not real prices."] if args.demo else []
    out = write_report(main, benches, cfg.backtest.output_dir, notes)
    print()
    print(comparison_table([main, *benches]))
    if main.data_report:
        print("\nData:\n  " + "\n  ".join(main.data_report.lines()))
    print(f"\nReport: {out / 'summary.md'}")
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    from tradeplat.validation.engine import make_context, open_lockbox, validate, write_scorecard

    cfg = _load(args)
    if args.demo:
        from tradeplat.core.config import PluginSpec

        cfg.data.providers["equity_daily"] = [PluginSpec(name="synthetic")]
        cfg.data.cache = False
        cfg.storage.url = "sqlite:///data/demo.db"
    names = (
        [n for n in registry.available()["strategy"] if registry.get("strategy", n).meta.family != "test"]  # type: ignore[attr-defined]
        if args.strategy == "all"
        else [args.strategy]
    )
    params = _parse_params(args.param)
    rc = 0
    for name in names:
        spec = StrategySpecFull(name=name, params=params if args.strategy != "all" else {})
        ctx = make_context(cfg, spec, apply_risk=not args.no_risk)
        print(f"\nValidating {name} (version {ctx.version}) ...", flush=True)
        sc = validate(ctx, progress=lambda m: print(m, flush=True))
        if args.open_lockbox:
            try:
                res = open_lockbox(ctx, sc)
                m = res["metrics"]
                print(
                    f"  LOCKBOX {res['start']}..{res['end']}: "
                    f"Sharpe {m.get('sharpe', 0):.2f}, CAGR {m.get('cagr', 0):.2%}"
                )
            except TradePlatError as e:
                print(f"  lockbox: {e}")
        path = write_scorecard(sc, ctx.out_dir)
        print(f"  VERDICT {sc.verdict}  ->  {path}")
        rc = rc or (0 if sc.verdict == "PASS" else 3)
    print(f"\nSummary: {Path(cfg.backtest.output_dir) / 'scorecards' / 'SUMMARY.md'}")
    return 0 if args.strategy == "all" else rc


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="tp", description="Personal trading research & execution platform")
    p.add_argument("--config", default=DEFAULT_CONFIG, help=f"YAML config (default {DEFAULT_CONFIG})")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("config", help="config tools")
    csub = c.add_subparsers(dest="sub", required=True)
    csub.add_parser("check", help="validate config and list loaded plug-ins").set_defaults(fn=cmd_config_check)

    sub.add_parser("plugins", help="list every registered plug-in").set_defaults(fn=cmd_plugins)
    sub.add_parser("strategies", help="list strategies with params and data needs").set_defaults(fn=cmd_strategies)

    d = sub.add_parser("data", help="data tools")
    dsub = d.add_subparsers(dest="sub", required=True)
    f = dsub.add_parser("fetch", help="download + cache daily bars")
    f.add_argument("symbols", nargs="+")
    f.add_argument("--start", default="2000-01-01")
    f.add_argument("--end")
    f.add_argument("--dataset", default="equity_daily")
    f.set_defaults(fn=cmd_data_fetch)
    dsub.add_parser("needs", help="which strategies are runnable with configured data").set_defaults(fn=cmd_data_needs)

    b = sub.add_parser("backtest", help="backtest one strategy vs benchmarks")
    b.add_argument("strategy")
    b.add_argument("--period", choices=["in_sample", "validation"], default="in_sample")
    b.add_argument("--start")
    b.add_argument("--end")
    b.add_argument("--param", action="append", help="override a param: --param entry=5")
    b.add_argument("--universe", help="comma-separated symbols to override the default universe")
    b.add_argument("--no-risk", action="store_true", help="skip risk rules (research only)")
    b.add_argument("--demo", action="store_true", help="use synthetic data (no API keys needed)")
    b.set_defaults(fn=cmd_backtest)

    v = sub.add_parser("validate", help="run the full validation protocol and write a scorecard")
    v.add_argument("strategy", help="strategy name, or 'all'")
    v.add_argument("--param", action="append", help="override a param: --param entry=5")
    v.add_argument("--no-risk", action="store_true", help="skip risk rules (research only)")
    v.add_argument("--open-lockbox", action="store_true", help="after a PASS, run the 2021+ lockbox ONCE")
    v.add_argument("--demo", action="store_true", help="use synthetic data (no API keys needed)")
    v.set_defaults(fn=cmd_validate)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not Path(args.config).exists():
        print(f"config not found: {args.config} (run from the repo root or pass --config)", file=sys.stderr)
        return 2
    try:
        return int(args.fn(args))
    except TradePlatError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
