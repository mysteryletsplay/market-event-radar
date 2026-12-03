"""Small HTTP helper: timeouts, retries with exponential backoff, no secret logging."""

from __future__ import annotations

import logging
import time
from typing import Any

import requests

from .logging_setup import mask_secrets

log = logging.getLogger(__name__)

DEFAULT_TIMEOUT = 15.0
# Yahoo rejects requests without a browser-like User-Agent.
USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) market-event-radar"
_RETRY_STATUS = {429, 500, 502, 503, 504}


class HttpError(RuntimeError):
    """Raised when a request finally fails. The message never contains secrets."""


def request_json(
    url: str,
    *,
    method: str = "GET",
    params: dict[str, Any] | None = None,
    json_body: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = DEFAULT_TIMEOUT,
    retries: int = 3,
    backoff: float = 1.0,
    session: requests.Session | None = None,
    sleep=time.sleep,
) -> Any:
    """Request ``url`` and return the decoded JSON body.

    Retries on connection errors and 429/5xx with exponential backoff.
    """
    sess = session or requests
    merged = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    merged.update(headers or {})
    safe_url = mask_secrets(url)
    last_error = "unknown error"
    for attempt in range(retries + 1):
        try:
            resp = sess.request(
                method, url, params=params, json=json_body, headers=merged, timeout=timeout
            )
            if resp.status_code in _RETRY_STATUS:
                last_error = f"HTTP {resp.status_code}"
            elif resp.status_code >= 400:
                raise HttpError(f"{method} {safe_url} failed: HTTP {resp.status_code}")
            else:
                return resp.json()
        except HttpError:
            raise
        except (requests.RequestException, ValueError) as exc:
            last_error = mask_secrets(f"{type(exc).__name__}: {exc}")
        if attempt < retries:
            delay = backoff * (2**attempt)
            log.warning("%s %s: %s; retry in %.1fs", method, safe_url, last_error, delay)
            sleep(delay)
    raise HttpError(f"{method} {safe_url} failed after {retries + 1} attempts: {last_error}")
