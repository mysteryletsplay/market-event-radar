"""High-level steps that tie data, analysis and output together."""

from __future__ import annotations

import logging
from datetime import UTC, datetime

from .config import Config
from .data import calendar as cal
from .data import prices as px
from .data.store import Store

log = logging.getLogger(__name__)


def update_prices(cfg: Config, store: Store, fetch=None) -> dict[str, str]:
    """Refresh daily history for every instrument. Returns ``{symbol: error}``."""
    errors: dict[str, str] = {}
    for inst in cfg.instruments:
        try:
            frame = px.load_instrument(cfg, inst, "1d", fetch=fetch)
            if frame.empty:
                raise px.PriceError("empty history")
            store.save_prices(inst.symbol, "1d", frame)
            log.info("prices %s: %d daily bars up to %s", inst.symbol, len(frame), frame.index[-1])
        except Exception as exc:  # one broken symbol must not stop the others
            errors[inst.symbol] = str(exc)[:200]
            log.error("prices %s failed: %s", inst.symbol, errors[inst.symbol])
    store.set_meta(
        "price_status",
        {"checked_at": datetime.now(UTC).isoformat(timespec="seconds"), "errors": errors},
    )
    return errors


def update_events(cfg: Config, store: Store, fetch=None) -> list[cal.SourceStatus]:
    """Refresh the calendar from both sources and remember each source's status."""
    events, statuses = cal.collect_events(cfg, **({"fetch": fetch} if fetch else {}))
    store.upsert_events(events)
    store.set_meta("calendar_status", [s.model_dump(mode="json") for s in statuses])
    return statuses


def update_data(cfg: Config, store: Store) -> dict:
    errors = update_prices(cfg, store)
    statuses = update_events(cfg, store)
    return {"price_errors": errors, "calendar": statuses}
