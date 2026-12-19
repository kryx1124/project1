"""Name -> class lookup for plug-ins.

Usage::

    @register_strategy("momentum")
    class Momentum(Strategy): ...

Then ``strategies: [{name: momentum, ...}]`` in YAML picks it up. Your own
plug-ins can live outside this package: list their modules under
``plugins:`` in the config and they are imported at startup.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any, TypeVar

from tradeplat.core.errors import ConfigError

T = TypeVar("T")

KINDS = ("data", "strategy", "risk", "broker", "notifier", "slippage", "commission", "validation")
_REGISTRY: dict[str, dict[str, type]] = {k: {} for k in KINDS}

BUILTIN_MODULES = [
    "tradeplat.data.providers.synthetic",
    "tradeplat.data.providers.csv_files",
    "tradeplat.data.providers.tiingo",
    "tradeplat.data.providers.yfinance_provider",
    "tradeplat.data.providers.alpaca_provider",
    "tradeplat.data.providers.fred",
    "tradeplat.data.providers.cboe",
    "tradeplat.strategies.benchmarks.buy_and_hold",
    "tradeplat.strategies.trend.ma_crossover",
    "tradeplat.strategies.mean_reversion.rsi2_pullback",
    "tradeplat.strategies.mean_reversion.consecutive_down_days",
    "tradeplat.strategies.macro.sixty_forty",
    "tradeplat.strategies.macro.faber_gtaa",
    "tradeplat.risk.rules.limits",
    "tradeplat.execution.costs",
    "tradeplat.execution.sim_broker",
    "tradeplat.monitoring.notifiers.console",
    "tradeplat.monitoring.notifiers.discord",
    "tradeplat.validation.steps",
]


def _register(kind: str, name: str) -> Callable[[type[T]], type[T]]:
    def deco(cls: type[T]) -> type[T]:
        existing = _REGISTRY[kind].get(name)
        if existing is not None and existing is not cls:
            raise ConfigError(f"{kind} plug-in '{name}' is already registered by {existing}")
        _REGISTRY[kind][name] = cls
        cls.name = name  # type: ignore[attr-defined]
        cls.plugin_kind = kind  # type: ignore[attr-defined]
        return cls

    return deco


def register_data(name: str) -> Callable[[type[T]], type[T]]:
    return _register("data", name)


def register_strategy(name: str) -> Callable[[type[T]], type[T]]:
    return _register("strategy", name)


def register_risk_rule(name: str) -> Callable[[type[T]], type[T]]:
    return _register("risk", name)


def register_broker(name: str) -> Callable[[type[T]], type[T]]:
    return _register("broker", name)


def register_notifier(name: str) -> Callable[[type[T]], type[T]]:
    return _register("notifier", name)


def register_slippage(name: str) -> Callable[[type[T]], type[T]]:
    return _register("slippage", name)


def register_commission(name: str) -> Callable[[type[T]], type[T]]:
    return _register("commission", name)


def register_validation_step(name: str) -> Callable[[type[T]], type[T]]:
    return _register("validation", name)


def load_plugins(extra_modules: list[str] | None = None) -> None:
    """Import built-in plug-ins plus any extra modules (your own plug-ins)."""
    for mod in [*BUILTIN_MODULES, *(extra_modules or [])]:
        try:
            importlib.import_module(mod)
        except ImportError as e:
            raise ConfigError(f"could not import plug-in module '{mod}': {e}") from e


def get(kind: str, name: str) -> type:
    try:
        return _REGISTRY[kind][name]
    except KeyError:
        known = ", ".join(sorted(_REGISTRY[kind])) or "(none)"
        raise ConfigError(f"unknown {kind} plug-in '{name}'. Known: {known}") from None


def create(kind: str, name: str, **params: Any) -> Any:
    cls = get(kind, name)
    try:
        return cls(**params)
    except TypeError as e:
        raise ConfigError(f"bad params for {kind} '{name}': {e}") from e


def available() -> dict[str, list[str]]:
    return {k: sorted(v) for k, v in _REGISTRY.items()}
