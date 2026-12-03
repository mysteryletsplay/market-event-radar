"""Logging setup with a filter that masks secrets."""

from __future__ import annotations

import logging
import os
import re

_SECRET_ENV = ("ANTHROPIC_API_KEY", "TELEGRAM_BOT_TOKEN")
# Telegram tokens appear inside request URLs: /bot<id>:<token>/method
_TELEGRAM_URL = re.compile(r"(/bot)\d+:[A-Za-z0-9_-]+")


def mask_secrets(text: str) -> str:
    """Replace known secret values in ``text`` with ``***``."""
    text = _TELEGRAM_URL.sub(r"\1***", text)
    for name in _SECRET_ENV:
        value = os.environ.get(name)
        if value and len(value) >= 6:
            text = text.replace(value, "***")
    return text


class SecretFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        try:
            message = record.getMessage()
        except Exception:  # pragma: no cover - malformed log call
            return True
        masked = mask_secrets(message)
        if masked != message:
            record.msg = masked
            record.args = ()
        return True


def setup_logging(level: str | None = None) -> None:
    level_name = (level or os.environ.get("RADAR_LOG_LEVEL") or "INFO").upper()
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s"))
    handler.addFilter(SecretFilter())
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(getattr(logging, level_name, logging.INFO))
    # Libraries that log full request URLs (which may contain the Telegram token).
    for noisy in ("urllib3", "httpx", "httpcore", "apscheduler", "yfinance", "peewee"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
