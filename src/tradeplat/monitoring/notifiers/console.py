from __future__ import annotations

from typing import Any

from tradeplat.core.interfaces import Notifier
from tradeplat.core.registry import register_notifier
from tradeplat.monitoring.logging import redact


@register_notifier("console")
class ConsoleNotifier(Notifier):
    def send(self, event: str, message: str, data: dict[str, Any] | None = None) -> None:
        print(f"[{event}] {redact(message)}" + (f" {redact(data)}" if data else ""))
