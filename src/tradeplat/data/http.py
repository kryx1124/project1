"""Tiny HTTP helper with timeouts and retries. Secrets never go into log lines."""

from __future__ import annotations

import time
from typing import Any

import requests
import structlog

from tradeplat.core.errors import DataError

log = structlog.get_logger("http")


def get(
    url: str,
    *,
    params: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    retries: int = 3,
    timeout: float = 30.0,
) -> requests.Response:
    last: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            r = requests.get(url, params=params, headers=headers, timeout=timeout)
            if r.status_code == 429 or r.status_code >= 500:
                raise DataError(f"HTTP {r.status_code}")
            if r.status_code >= 400:
                # 4xx other than 429: retrying won't help.
                raise DataError(f"HTTP {r.status_code} from {url.split('?')[0]}: {r.text[:200]}")
            return r
        except DataError as e:
            if "HTTP 4" in str(e) and "429" not in str(e):
                raise
            last = e
        except requests.RequestException as e:
            last = e
        wait = 2**attempt
        log.warning("http_retry", url=url.split("?")[0], attempt=attempt, wait_s=wait, error=str(last)[:200])
        time.sleep(wait)
    raise DataError(f"request failed after {retries} attempts: {url.split('?')[0]}: {last}")
