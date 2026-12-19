"""Config: YAML (behaviour) + .env (secrets). Validated at startup so typos fail loudly."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from tradeplat.core import registry
from tradeplat.core.errors import ConfigError
from tradeplat.core.models import Mode


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PluginSpec(_Strict):
    """A plug-in picked by name, with free-form params passed to its constructor."""

    name: str
    params: dict[str, Any] = Field(default_factory=dict)


class StrategySpec(PluginSpec):
    allocation: float = Field(1.0, gt=0, le=1)


class DataConfig(_Strict):
    # dataset key -> ordered provider chain. First provider that returns data wins;
    # which one was used is recorded in every report.
    providers: dict[str, list[PluginSpec]] = Field(
        default_factory=lambda: {
            "equity_daily": [PluginSpec(name="tiingo"), PluginSpec(name="yfinance")],
            "vix": [PluginSpec(name="cboe")],
            "macro": [PluginSpec(name="fred")],
        }
    )
    cache: bool = True
    # Extend young ETFs with older proxies (logged). Set to {} to disable.
    proxies: dict[str, str] | None = None
    # Missing sessions tolerated per symbol (after its first bar) before refusing to run.
    max_missing_pct: float = Field(0.5, ge=0, le=100)

    @field_validator("providers", mode="before")
    @classmethod
    def _chains(cls, v: Any) -> Any:
        out = {}
        for k, chain in (v or {}).items():
            chain = chain if isinstance(chain, list) else [chain]
            out[k] = [{"name": x} if isinstance(x, str) else x for x in chain]
        return out


class PortfolioConfig(_Strict):
    # Skip trades smaller than this % of equity (avoids churning on tiny drifts).
    min_trade_pct: float = Field(1.0, ge=0)
    fractional_shares: bool = False


class ExecutionConfig(_Strict):
    broker: PluginSpec = PluginSpec(name="sim")
    slippage: PluginSpec = PluginSpec(name="fixed_bps", params={"bps": 5})
    commission: PluginSpec = PluginSpec(name="zero")
    allow_short: bool = False
    allow_margin: bool = False
    allow_options: bool = False

    @field_validator("broker", "slippage", "commission", mode="before")
    @classmethod
    def _str(cls, v: Any) -> Any:
        return {"name": v} if isinstance(v, str) else v


class DateRange(_Strict):
    start: date
    end: date

    @model_validator(mode="after")
    def _order(self) -> DateRange:
        if self.end <= self.start:
            raise ValueError("end must be after start")
        return self


class BacktestConfig(_Strict):
    initial_cash: float = Field(100_000, gt=0)
    # The validation protocol's fixed three-way split. The lockbox is opened once
    # per strategy version by the validation engine, never by a plain backtest.
    in_sample: DateRange = DateRange(start=date(2000, 1, 1), end=date(2014, 12, 31))
    validation: DateRange = DateRange(start=date(2015, 1, 1), end=date(2020, 12, 31))
    lockbox: DateRange = DateRange(start=date(2021, 1, 1), end=date(2099, 12, 31))
    output_dir: str = "reports"
    benchmarks: list[str] = Field(default_factory=lambda: ["buy_and_hold", "sixty_forty"])

    @model_validator(mode="after")
    def _no_overlap(self) -> BacktestConfig:
        rs = [self.in_sample, self.validation, self.lockbox]
        for a, b in zip(rs, rs[1:], strict=False):
            if b.start <= a.end:
                raise ValueError("in_sample < validation < lockbox ranges must not overlap")
        return self


class ValidationConfig(_Strict):
    """Section 6 protocol settings. Gates are the owner's rules; change with care."""

    wf_train_years: int = Field(5, ge=1)
    wf_test_years: int = Field(1, ge=1)
    cv_folds: int = Field(5, ge=2)
    purge_days: int = Field(10, ge=0)  # drop this many sessions either side of each test fold
    embargo_pct: float = Field(1.0, ge=0)  # and this % of sessions after it
    plateau_ratio: float = Field(0.7, gt=0, le=1)  # neighbours must keep >= 70% of the best Sharpe
    dsr_min: float = Field(0.95, gt=0, lt=1)
    mc_runs: int = Field(1000, ge=100)
    stress_cost_multiplier: float = Field(2.0, ge=1)
    stress_delay_bars: int = Field(1, ge=1)
    min_trades: int = Field(100, ge=0)
    # Per-horizon overrides (I intraday / S swing / P position). Slow monthly strategies trade rarely.
    min_trades_by_horizon: dict[str, int] = Field(default_factory=lambda: {"P": 60})
    min_oos_is_sharpe_ratio: float = Field(0.5, ge=0)
    wf_min_efficiency: float = Field(0.5, ge=0)
    paper_days: int = Field(60, ge=0)
    cross_market_min_pass_pct: float = Field(50.0, ge=0, le=100)
    grids: dict[str, dict[str, list[Any]]] = Field(default_factory=dict)  # override param_grid
    cross_markets: dict[str, list[list[str]]] = Field(default_factory=dict)  # override cross_markets
    steps: list[str] = Field(
        default_factory=lambda: [
            "splits",
            "walk_forward",
            "purged_cv",
            "param_stability",
            "deflated_sharpe",
            "cross_market",
            "monte_carlo",
            "stress",
            "gates",
            "paper",
        ]
    )


class ScheduleConfig(_Strict):
    # Daily strategies decide after the close and trade at the next open.
    run_at: str = "16:15"  # America/New_York


class AlertsConfig(_Strict):
    notifiers: list[PluginSpec] = Field(
        default_factory=lambda: [PluginSpec(name="console"), PluginSpec(name="discord")]
    )
    events: list[str] = Field(default_factory=lambda: ["fill", "error", "risk_halt", "kill_switch"])

    @field_validator("notifiers", mode="before")
    @classmethod
    def _strs(cls, v: Any) -> Any:
        return [{"name": x} if isinstance(x, str) else x for x in v]


class StorageConfig(_Strict):
    url: str = "sqlite:///data/tradeplat.db"


class StrategySpecFull(StrategySpec):
    universe: list[str] | None = None  # override the strategy's default universe


class AppConfig(_Strict):
    mode: Mode = Mode.PAPER
    plugins: list[str] = Field(default_factory=list)  # extra modules with your own plug-ins
    etf_file: str | None = "universes/etfs.txt"  # which symbols the ETF risk limit applies to
    data: DataConfig = DataConfig()
    strategies: list[StrategySpecFull] = Field(default_factory=list)
    portfolio: PortfolioConfig = PortfolioConfig()
    risk: list[PluginSpec] = Field(default_factory=list)
    execution: ExecutionConfig = ExecutionConfig()
    backtest: BacktestConfig = BacktestConfig()
    validation: ValidationConfig = ValidationConfig()
    schedule: ScheduleConfig = ScheduleConfig()
    alerts: AlertsConfig = AlertsConfig()
    storage: StorageConfig = StorageConfig()
    # Set only when the config file was loaded from disk.
    source_path: str | None = None

    @field_validator("risk", mode="before")
    @classmethod
    def _risk_shorthand(cls, v: Any) -> Any:
        """Allow ``- max_position_pct: {limit: 5}`` as shorthand for name/params."""
        out: list[Any] = []
        for item in v or []:
            if isinstance(item, str):
                out.append({"name": item})
            elif isinstance(item, dict) and "name" not in item and len(item) == 1:
                ((name, params),) = item.items()
                out.append({"name": name, "params": params or {}})
            else:
                out.append(item)
        return out

    @model_validator(mode="after")
    def _checks(self) -> AppConfig:
        total = sum(s.allocation for s in self.strategies)
        if total > 1.0 + 1e-9:
            raise ValueError(f"strategy allocations add up to {total:.2f}; must be <= 1.0")
        if self.execution.allow_options:
            raise ValueError("options trading is not implemented; set allow_options: false")
        return self

    def _resolve(self, rel: str) -> Path:
        base = Path(self.source_path).parent if self.source_path else Path("config")
        return (base / rel).resolve()

    def etfs(self) -> set[str]:
        if not self.etf_file:
            return set()
        path = self._resolve(self.etf_file)
        if not path.exists():
            raise ConfigError(f"etf_file not found: {path}")
        return {ln.split("#", 1)[0].strip().upper() for ln in path.read_text().splitlines()} - {""}

    def validate_plugins(self) -> None:
        """Check every named plug-in exists and accepts its params."""
        registry.load_plugins(self.plugins)
        for chain in self.data.providers.values():
            for p in chain:
                registry.get("data", p.name)
        registry.get("broker", self.execution.broker.name)
        registry.get("slippage", self.execution.slippage.name)
        registry.get("commission", self.execution.commission.name)
        for s in self.strategies:
            registry.create("strategy", s.name, universe=s.universe, **s.params)
        for r in self.risk:
            registry.create("risk", r.name, **r.params)
        for n in self.alerts.notifiers:
            registry.get("notifier", n.name)


class Secrets(BaseSettings):
    """Loaded only from environment / .env. Never logged (SecretStr masks them)."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    alpaca_paper_api_key: SecretStr | None = None
    alpaca_paper_secret_key: SecretStr | None = None
    alpaca_live_api_key: SecretStr | None = None
    alpaca_live_secret_key: SecretStr | None = None
    discord_webhook_url: SecretStr | None = None
    tiingo_api_key: SecretStr | None = None
    fred_api_key: SecretStr | None = None

    def all_values(self) -> list[str]:
        vals = []
        for v in self.__dict__.values():
            if isinstance(v, SecretStr) and v.get_secret_value():
                vals.append(v.get_secret_value())
        return vals


def load_config(path: str | Path) -> AppConfig:
    p = Path(path)
    if not p.exists():
        raise ConfigError(f"config file not found: {p}")
    raw = yaml.safe_load(p.read_text()) or {}
    if not isinstance(raw, dict):
        raise ConfigError("config root must be a mapping")
    raw["source_path"] = str(p.resolve())
    try:
        return AppConfig.model_validate(raw)
    except Exception as e:  # pydantic ValidationError -> readable ConfigError
        raise ConfigError(f"invalid config {p}:\n{e}") from e


def check_live_gate(cfg: AppConfig, secrets: Secrets, confirmed_flag: bool) -> None:
    """Live trading needs ALL of: mode: live, separate live keys, and the CLI confirmation flag."""
    if cfg.mode != Mode.LIVE:
        return
    problems = []
    if not (secrets.alpaca_live_api_key and secrets.alpaca_live_secret_key):
        problems.append("ALPACA_LIVE_API_KEY / ALPACA_LIVE_SECRET_KEY are not set in .env")
    elif secrets.alpaca_paper_api_key and (
        secrets.alpaca_live_api_key.get_secret_value() == secrets.alpaca_paper_api_key.get_secret_value()
    ):
        problems.append("live key must be different from the paper key")
    if not confirmed_flag:
        problems.append("missing --i-understand-live flag")
    if problems:
        raise ConfigError("LIVE MODE REFUSED: " + "; ".join(problems))
