# tradeplat: personal trading research & execution platform

A personal, automated trading system: market data → rule-based strategies → rigorous
backtests → (later) paper and live execution through Alpaca. **Paper is the default.
Live trading only happens when it is explicitly turned on.**

The main design goal is **easy customization**. Every moving part is a plug-in picked by name in
YAML: data providers, strategies, risk rules, slippage/commission models, brokers and notifiers.

## Status

| Phase | Scope | Status |
|---|---|---|
| 1a | Core, data layer, backtester, strategies 1/12/19/44/45, SPY + 60/40 benchmarks | done |
| 1b | Validation engine (walk-forward, purged CV, deflated Sharpe, Monte Carlo, stress, lockbox, scorecards) | **done** |
| 2 | Regime engine (historical tags, simulators, scenarios) + full metrics report | |
| 3 | Remaining free-data stock/ETF strategies + original hypotheses; paid-data proposal | |
| 4 | Options backtesting + options strategies (needs paid chain data, ask first) | |
| 5 | Risk manager (persisted halts) + allocator + Alpaca paper trading | |
| 6 | Dashboard + Discord alerts + kill switch | |
| 7 | Live trading (only on explicit go-ahead) | |

## Quick start (Windows PowerShell; macOS/Linux are the same with `/` paths)

```powershell
# 1. install uv once: https://docs.astral.sh/uv/getting-started/installation/
uv venv -p 3.12
uv pip install -e ".[alpaca,research,dev]"
.venv\Scripts\activate

# 2. secrets (never committed)
copy .env.example .env      # then fill in TIINGO_API_KEY at minimum

# 3. try it without any keys (synthetic random-walk data)
tp backtest rsi2_pullback --demo

# 4. real data
tp data fetch SPY QQQ AGG --start 1999-01-01
tp backtest rsi2_pullback                       # in-sample 2000-2014
tp backtest rsi2_pullback --period validation   # 2015-2020
tp backtest ma_crossover --param fast=20 --param slow=100
tp backtest sixty_forty --no-risk               # research view without the 5% cap
```

## Validating a strategy (the scorecard)

```powershell
uv run tp validate rsi2_pullback        # full protocol, about 1-2 minutes per strategy
uv run tp validate all                  # every strategy; summary in reports\scorecards\SUMMARY.md
uv run tp validate ma_crossover --open-lockbox   # ONLY after a PASS: runs 2021+ once, forever
```

| # | Step | Passes when |
|---|---|---|
| 1 | Three-way split | info: IS 2000-14, validation 2015-20, lockbox 2021+ |
| 2 | Walk-forward, rolling + anchored (5y train / 1y test) | stitched out-of-sample Sharpe > 0 and >= 50% of in-sample |
| 3 | Purged + embargoed 5-fold CV | mean test-fold Sharpe > 0 and >= 50% of train |
| 4 | Parameter stability heatmap | neighbours of the best setting keep >= 70% of its Sharpe (plateau, not spike) |
| 5 | Deflated Sharpe ratio | >= 0.95 after counting every variant ever tried (trial registry) |
| 6 | Cross-market | positive Sharpe on >= half of the alternative markets |
| 7 | Monte Carlo (bootstrap + reshuffle trades) | 5th-percentile total return > 0 |
| 8 | Stress: 2x costs, +1 bar delay | still profitable under both |
| 9 | Gates | >= 100 trades (60 for monthly/position [P] strategies) and validation Sharpe >= 50% of in-sample |
| 10 | Paper trading | pending: 60 days (Phase 5) |

Every variant run is logged in the trial registry (SQLite). The lockbox can be opened once per
strategy *version*; any change to the strategy's code, params or universe makes a new version.
All thresholds live under `validation:` in the config; grids and alternative markets come from each
strategy's `param_grid` / `cross_markets` and can be overridden there too. Add your own step with
`@register_validation_step`.

Note: with the 5%-per-ticker cap the strategies hold mostly cash, so returns look small; Sharpe-based
checks are largely unaffected. Use `--no-risk` for a research view without the caps.

Each backtest writes `reports/<strategy>_<dates>_<time>/` with `summary.md`, `equity.png`,
`trades.csv`, `fills.csv`, `risk_rejections.csv`, `equity.csv` and `summary.json`.

Other commands: `tp config check`, `tp plugins`, `tp strategies`, `tp data needs`.

## How the pieces fit

```
DataView (point-in-time) → Strategy.target_weights → combine by allocation → rebalancer (orders)
      → RiskManager (every order, every mode) → Broker (SimBroker in backtests, Alpaca later)
```

- Signals are computed on the **close**; orders fill at the **next session's open** with slippage and commission.
- Strategies only see a `DataView` that ends at the decision date, so look-ahead is impossible by
  construction. A test perturbs future prices and checks earlier decisions don't change.
- The same `run_cycle` (`src/tradeplat/core/engine.py`) will drive paper and live trading.
- Risk rules run in backtests too, so results respect the same limits as trading.
  Benchmarks (SPY buy-and-hold, 60/40) run without risk limits as a fair reference.

## Customizing

**Add a strategy:** create a file anywhere, e.g. `my_strats/breakout.py`:

```python
from tradeplat.core.interfaces import Strategy, DataView
from tradeplat.core.models import StrategyMeta, Horizon
from tradeplat.core.registry import register_strategy

@register_strategy("my_breakout")
class MyBreakout(Strategy):
    meta = StrategyMeta(id="X1", title="20-day breakout", family="original",
                        horizon=Horizon.SWING, universe=("SPY", "QQQ"))
    defaults = {"lookback": 20}

    @property
    def warmup_bars(self): return self.params["lookback"] + 1

    def target_weights(self, data: DataView):
        n = self.params["lookback"]
        out = {}
        for s in self.universe:
            if data.has(s, n + 1):
                c = data.close(s, n + 1)
                if c.iloc[-1] > c.iloc[:-1].max():
                    out[s] = 1 / len(self.universe)
        return out      # or None for "no change today"
```

Then add `plugins: [my_strats.breakout]` to the config and run `tp backtest my_breakout`.
Unknown params are an error, so typos never silently do nothing.

**Add a risk rule, data provider, slippage/commission model or notifier:** same pattern with
`@register_risk_rule`, `@register_data`, `@register_slippage`, `@register_commission` or
`@register_notifier`, then refer to it by name in `config/default.yaml`.

**Change limits:** edit the `risk:` list in `config/default.yaml`. Current limits: 5% per ticker
(ETFs included), 100% gross exposure, 2% daily loss halt, 5% weekly loss halt, 25 orders/day,
long-only, no margin. `long_only` and `no_margin` are always enforced unless `execution.allow_short`
/ `allow_margin` are set.

## Data

| Dataset | Configured source | Notes |
|---|---|---|
| Daily stocks/ETFs | `tiingo` → `yfinance` fallback | Tiingo free key; yfinance is research-only and is refused in paper/live |
| VIX family | `cboe` | free CSVs |
| Macro | `fred` | key optional |
| Paper/live "today" | `alpaca` | Phase 5 |

- **Proxy splicing:** ETFs that launched after 2000 (AGG, EFA, IEF, VNQ, ...) are extended with
  older mutual funds (`src/tradeplat/data/proxies.py`). Every splice is listed in the report.
  Disable with `data.proxies: {}`. DBC has no free proxy, so GTAA holds cash for it until 2006.
- **Gaps:** if more than `data.max_missing_pct` of sessions are missing for a symbol, the run stops.
  It never guesses.
- Cache: `data/tradeplat.db` (SQLite; `storage.url` can point at Postgres later).
- `tp data needs` shows which datasets are free, which are paid, and which strategies each blocks.

## Safety

- Default mode is paper. Live needs `mode: live`, **separate** live keys in `.env`, and a
  `--i-understand-live` flag (`check_live_gate`, tested).
- Secrets live only in `.env` (gitignored). Logs redact anything that looks like a key, plus the
  actual secret values.
- The lockbox period (2021+) is refused by `tp backtest`. Only the validation engine (Phase 1b)
  opens it, once per strategy version.

## Development

```bash
pytest          # 103 tests: risk rules (incl. property tests), fills, metrics, look-ahead, data, strategies, validation
ruff check src tests && ruff format --check src tests && mypy src
```
