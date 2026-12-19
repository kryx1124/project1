"""Deterministic client order ids, so resubmitting the same decision is a no-op at the broker."""

from __future__ import annotations

import hashlib

import pandas as pd


def make_client_order_id(decision_time: pd.Timestamp, symbol: str, side: str, qty: float, tag: str = "tp") -> str:
    key = f"{decision_time.isoformat()}|{symbol}|{side}|{qty:.6f}"
    digest = hashlib.sha256(key.encode()).hexdigest()[:20]
    # Alpaca allows up to 128 chars; keep it short and readable.
    return f"{tag}-{decision_time.strftime('%Y%m%d%H%M')}-{symbol}-{digest}"
