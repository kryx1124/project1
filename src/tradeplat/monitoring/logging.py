"""Structured JSON logs with secret redaction.

Every decision and order is logged with its reason. Anything that looks like a
secret (by key name or by matching a loaded secret value) is replaced with ***.
"""

from __future__ import annotations

import logging
import re
import sys
from collections.abc import Mapping, MutableMapping
from pathlib import Path
from typing import Any

import structlog

_SECRET_KEYS = re.compile(r"(key|secret|token|password|webhook|authorization)", re.I)
_secret_values: list[str] = []


def register_secrets(values: list[str]) -> None:
    _secret_values.extend(v for v in values if v and len(v) >= 6)


def redact(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: ("***" if _SECRET_KEYS.search(str(k)) else redact(v)) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return type(obj)(redact(v) for v in obj)
    if isinstance(obj, str):
        for s in _secret_values:
            if s in obj:
                obj = obj.replace(s, "***")
        return obj
    return obj


def _redact_processor(_: Any, __: str, event_dict: MutableMapping[str, Any]) -> Mapping[str, Any]:
    return redact(event_dict)  # type: ignore[no-any-return]


def configure(log_dir: str | Path = "logs", console_level: str = "WARNING", file_level: str = "INFO") -> None:
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(logging.DEBUG)
    fh = logging.FileHandler(Path(log_dir) / "tradeplat.jsonl", encoding="utf-8")
    fh.setLevel(file_level)
    ch = logging.StreamHandler(sys.stderr)
    ch.setLevel(console_level)
    root.addHandler(fh)
    root.addHandler(ch)
    structlog.configure(
        processors=[
            structlog.stdlib.add_log_level,
            structlog.stdlib.add_logger_name,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            _redact_processor,
            structlog.processors.JSONRenderer(),
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=False,
    )
