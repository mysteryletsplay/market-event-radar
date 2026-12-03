"""Minimal Telegram Bot API client over HTTPS (no extra dependency)."""

from __future__ import annotations

import logging
from typing import Any

from ..http import HttpError, request_json

log = logging.getLogger(__name__)

API = "https://api.telegram.org/bot{token}/{method}"
MAX_LENGTH = 4000  # Telegram's limit is 4096 characters


class TelegramError(RuntimeError):
    pass


def split_message(text: str, limit: int = MAX_LENGTH) -> list[str]:
    """Split long text at line breaks so that every part fits into one message."""
    parts: list[str] = []
    current = ""
    for line in text.split("\n"):
        while len(line) > limit:
            if current:
                parts.append(current)
                current = ""
            parts.append(line[:limit])
            line = line[limit:]
        if current and len(current) + 1 + len(line) > limit:
            parts.append(current)
            current = line
        else:
            current = f"{current}\n{line}" if current else line
    if current:
        parts.append(current)
    return parts


class TelegramClient:
    """Sends messages to ONE configured chat and reads commands from that chat only."""

    def __init__(self, token: str | None, chat_id: str | None, request=request_json):
        self._token = token
        self.chat_id = str(chat_id) if chat_id else None
        self._request = request

    @property
    def configured(self) -> bool:
        return bool(self._token and self.chat_id)

    def _call(self, method: str, payload: dict[str, Any], timeout: float = 15.0) -> Any:
        if not self._token:
            raise TelegramError("TELEGRAM_BOT_TOKEN is not set")
        try:
            data = self._request(
                API.format(token=self._token, method=method),
                method="POST",
                json_body=payload,
                timeout=timeout,
                retries=2,
            )
        except HttpError as exc:  # message is already masked
            raise TelegramError(str(exc)) from exc
        if not isinstance(data, dict) or not data.get("ok"):
            description = data.get("description") if isinstance(data, dict) else "bad response"
            raise TelegramError(f"Telegram {method} failed: {description}")
        return data.get("result")

    def send(self, text: str) -> None:
        """Send HTML-formatted text to the configured chat (split if too long)."""
        if not self.configured:
            raise TelegramError("Telegram is not configured (token and chat id needed)")
        for part in split_message(text):
            self._call(
                "sendMessage",
                {
                    "chat_id": self.chat_id,
                    "text": part,
                    "parse_mode": "HTML",
                    "disable_web_page_preview": True,
                },
            )

    def get_updates(self, offset: int | None, poll_seconds: int = 25) -> list[dict]:
        payload: dict[str, Any] = {"timeout": poll_seconds, "allowed_updates": ["message"]}
        if offset is not None:
            payload["offset"] = offset
        return self._call("getUpdates", payload, timeout=poll_seconds + 10) or []

    def is_authorised(self, update: dict) -> bool:
        """Only the configured chat may talk to the bot."""
        chat = ((update.get("message") or {}).get("chat") or {}).get("id")
        return chat is not None and str(chat) == self.chat_id
