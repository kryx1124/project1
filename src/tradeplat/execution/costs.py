"""Slippage and commission models (plug-ins). Used by the simulated broker."""

from __future__ import annotations

from tradeplat.core.models import Side
from tradeplat.core.registry import register_commission, register_slippage


@register_slippage("none")
class NoSlippage:
    def __init__(self) -> None: ...

    def apply(self, price: float, side: Side, qty: float, bar_volume: float) -> float:
        return price


@register_slippage("fixed_bps")
class FixedBpsSlippage:
    """Pay ``bps`` basis points worse than the reference price on every fill."""

    def __init__(self, bps: float = 5.0) -> None:
        if bps < 0:
            raise ValueError("bps must be >= 0")
        self.bps = bps

    def apply(self, price: float, side: Side, qty: float, bar_volume: float) -> float:
        adj = price * self.bps / 10_000
        return price + adj if side == Side.BUY else price - adj


@register_slippage("volume_impact")
class VolumeImpactSlippage:
    """``base_bps`` plus extra cost that grows with the order's share of bar volume."""

    def __init__(self, base_bps: float = 2.0, impact_bps_per_pct: float = 1.0) -> None:
        self.base_bps = base_bps
        self.impact = impact_bps_per_pct

    def apply(self, price: float, side: Side, qty: float, bar_volume: float) -> float:
        # Proxy-spliced history has no volume; fall back to the base cost there.
        pct_of_volume = 100 * qty / bar_volume if bar_volume > 0 else 0.0
        bps = self.base_bps + self.impact * pct_of_volume
        adj = price * bps / 10_000
        return price + adj if side == Side.BUY else price - adj


@register_commission("zero")
class ZeroCommission:
    def __init__(self) -> None: ...

    def cost(self, price: float, qty: float) -> float:
        return 0.0


@register_commission("per_share")
class PerShareCommission:
    def __init__(self, rate: float = 0.005, minimum: float = 1.0) -> None:
        self.rate, self.minimum = rate, minimum

    def cost(self, price: float, qty: float) -> float:
        return max(self.minimum, self.rate * qty)


@register_commission("pct")
class PctCommission:
    def __init__(self, bps: float = 1.0) -> None:
        self.bps = bps

    def cost(self, price: float, qty: float) -> float:
        return price * qty * self.bps / 10_000
