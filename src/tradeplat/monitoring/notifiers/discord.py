"""Discord alerts through a channel webhook (DISCORD_WEBHOOK_URL in .env)."""

from __future__ import annotations

from typing import Any

import requests
import structlog

from tradeplat.core.interfaces import Notifier
from tradeplat.core.registry import register_notifier
from tradeplat.monitoring.logging import redact

log = structlog.get_logger("discord")

COLORS = {"fill": 0x16A34A, "error": 0xDC2626, "risk_halt": 0xD97706, "kill_switch": 0x7C3AED}


@register_notifier("discord")
class DiscordNotifier(Notifier):
    def __init__(self, webhook_url: str | None = None) -> None:
        if webhook_url is None:
            from tradeplat.core.config import Secrets

            s = Secrets().discord_webhook_url
            webhook_url = s.get_secret_value() if s else None
        self._url = webhook_url

    def send(self, event: str, message: str, data: dict[str, Any] | None = None) -> None:
        if not self._url:
            log.warning("discord_not_configured", alert_event=event)
            return
        fields = [{"name": str(k), "value": str(v)[:1000], "inline": True} for k, v in (redact(data) or {}).items()][
            :20
        ]
        payload = {
            "embeds": [
                {
                    "title": event.replace("_", " ").title(),
                    "description": redact(message)[:4000],
                    "color": COLORS.get(event, 0x2563EB),
                    "fields": fields,
                }
            ]
        }
        try:
            r = requests.post(self._url, json=payload, timeout=10)
            if r.status_code >= 300:
                log.error("discord_failed", status=r.status_code)
        except requests.RequestException as e:
            log.error("discord_failed", error=str(e)[:200])
