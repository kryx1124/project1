# CLAUDE.md: working notes for this repo

## What this is
Personal automated trading platform (owner: rukku). Python 3.12, package `tradeplat` in `src/`.
Paper trading by default; live only on the owner's explicit say-so. Strategy specifics are
boilerplate; the priority is that everything is a swappable plug-in driven by YAML.

## Key decisions (keep in sync with README)
- Daily (EOD/swing) first; intraday 1-5 min later. Signals on close, fill next open.
- Runs locally on the owner's Windows laptop (no VM for now). Alerts: Discord webhook.
- Broker: Alpaca (paper first). Options: Alpaca L1-3, multi-leg only same-expiry, so calendars and
  diagonals stay backtest-only. SPX strategies execute on XSP if enabled, else SPY.
- Data budget $0 until Phase 3 is done; then propose paid data. Never buy anything without asking.
- Daily history: Tiingo free tier primary, yfinance research-only fallback (refused in paper/live).
- Young ETFs are spliced with older mutual-fund proxies (logged in reports).
- Risk (config/default.yaml): 5% per ticker INCLUDING ETFs (owner's explicit choice), 100% gross,
  2% daily halt, 5% weekly halt (until manual review in paper/live), 25 orders/day, long-only,
  no margin. Options: max 2% of equity at risk per trade, defined-risk only (Phase 4/5).
  Benchmarks run without risk limits.
- Validation splits: IS 2000-2014, validation 2015-2020, lockbox 2021+ (opened once by the
  validation engine; `tp backtest` refuses it). Gates: OOS Sharpe >= 50% of IS Sharpe,
  >= 100 trades (60 for [P] position strategies, owner decision 2026-12-19), 60 paper days before live.

## Conventions
- Daily bars: DataFrame indexed by tz-naive session date, columns open/high/low/close/volume, adjusted.
- Plug-ins register with `@register_*("name")` in `core/registry.py`; add new built-in modules to
  `BUILTIN_MODULES`. Users' own plug-ins go in config `plugins:`.
- Strategies return target weights (or None = no change). They never size or place orders.
- The broker is only called from `core/engine.run_cycle` after `RiskManager.review`.
- Fail safe: raise `DataError`/`ConfigError`/etc. rather than fill or guess.
- A validation step that crashes is scored FAIL, never PASS. Data/config errors abort the run.
- Strategy speed matters (called ~5,000x per backtest): prefer `DataView.close_array` + numpy.
- Tests: `pytest`; lint: `ruff check`, `ruff format`, `mypy src`. CI in `.github/workflows/ci.yml`.

## Status
- Phase 1a done: core, data layer (tiingo, yfinance, alpaca, fred, cboe, csv, synthetic), cache,
  proxies, backtester, metrics/report, strategies 1, 12, 19, 44, 45 + buy_and_hold benchmark.
- Phase 1b done: `tradeplat.validation` (trial registry + lockbox in SQLite, steps as plug-ins,
  scorecards in reports/scorecards). Grid runs cover IS+validation once per combo; walk-forward and
  CV slice those daily returns. Built-in strategies use numpy indicators for speed (~5s per 21y run).
- Next: Phase 2 regime engine + full metrics report. Ken French + EDGAR providers come with Phases 2/3.
