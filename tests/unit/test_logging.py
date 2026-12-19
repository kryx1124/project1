from __future__ import annotations

import json
import logging

import structlog

from tradeplat.monitoring import logging as tlog


def test_secrets_redacted_from_logs(tmp_path):
    tlog.configure(log_dir=tmp_path, console_level="CRITICAL")
    tlog.register_secrets(["SUPERSECRET123"])
    log = structlog.get_logger("t")
    log.info("connect", api_key="abc", url="https://x/?token=SUPERSECRET123", nested={"secret": "s"})
    for h in logging.getLogger().handlers:
        h.flush()
    line = (tmp_path / "tradeplat.jsonl").read_text().strip().splitlines()[-1]
    assert "SUPERSECRET123" not in line and '"abc"' not in line
    rec = json.loads(line)
    assert rec["api_key"] == "***" and rec["nested"]["secret"] == "***"
