"""Economic calendar: Forex Factory weekly JSON merged with the manual events.yaml.

Manual entries take precedence. Every source is fetched independently; if one
fails the other still delivers and the failure is reported via ``SourceStatus``.
"""

from __future__ import annotations

import logging
import re
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import yaml
from pydantic import BaseModel, Field

from ..config import Config
from ..http import HttpError, request_json

log = logging.getLogger(__name__)

# Event kinds that get scenarios, reminders and a backtest.
KIND_LABELS_DE = {
    "fomc": "Fed-Zinsentscheid",
    "fomc_presser": "Fed-Pressekonferenz",
    "ecb": "EZB-Zinsentscheid",
    "ecb_presser": "EZB-Pressekonferenz",
    "nfp": "US-Arbeitsmarktbericht",
    "us_cpi": "US-Inflation (CPI)",
    "ez_cpi": "Eurozone-Inflation (HVPI, Schnellschätzung)",
    "other": "Sonstiger Termin",
}
BACKTEST_KINDS = ("fomc", "ecb", "nfp", "us_cpi", "ez_cpi")
# Press conferences belong to the decision of the same day.
PARENT_KIND = {"fomc_presser": "fomc", "ecb_presser": "ecb"}

# (currency, regex on lower-cased title, kind, is_primary)
_RULES: list[tuple[str, str, str, bool]] = [
    ("USD", r"^non-farm employment change", "nfp", True),
    ("USD", r"^unemployment rate", "nfp", False),
    ("USD", r"^average hourly earnings", "nfp", False),
    ("USD", r"^cpi y/y", "us_cpi", True),
    ("USD", r"^cpi m/m", "us_cpi", False),
    ("USD", r"^core cpi [my]/[my]", "us_cpi", False),
    ("USD", r"^federal funds rate", "fomc", True),
    ("USD", r"^fomc (statement|economic projections)", "fomc", False),
    ("USD", r"^fomc press conference", "fomc_presser", True),
    ("EUR", r"^main refinancing rate", "ecb", True),
    ("EUR", r"^monetary policy statement", "ecb", False),
    ("EUR", r"^ecb press conference", "ecb_presser", True),
    ("EUR", r"^cpi flash estimate y/y", "ez_cpi", True),
    ("EUR", r"^core cpi flash estimate y/y", "ez_cpi", False),
]


class EventDetail(BaseModel):
    name: str
    forecast: str | None = None
    previous: str | None = None
    actual: str | None = None


class Event(BaseModel):
    id: str
    title: str
    kind: str = "other"
    currency: str = ""
    impact: str = "High"
    time: datetime  # timezone-aware, UTC
    forecast: str | None = None
    previous: str | None = None
    actual: str | None = None
    notes: str = ""
    source: str = "manual"
    details: list[EventDetail] = Field(default_factory=list)

    def local_time(self, tz: str) -> datetime:
        return self.time.astimezone(ZoneInfo(tz))

    @property
    def label_de(self) -> str:
        return KIND_LABELS_DE.get(self.kind, self.title)

    @property
    def backtest_kind(self) -> str | None:
        kind = PARENT_KIND.get(self.kind, self.kind)
        return kind if kind in BACKTEST_KINDS else None


class SourceStatus(BaseModel):
    name: str
    ok: bool
    count: int = 0
    error: str | None = None
    checked_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


def classify(title: str, currency: str) -> tuple[str, bool]:
    """Return ``(kind, is_primary)`` for a calendar title."""
    lowered = title.strip().lower()
    for cur, pattern, kind, primary in _RULES:
        if cur == currency and re.search(pattern, lowered):
            return kind, primary
    return "other", True


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def event_id(kind: str, title: str, currency: str, when: datetime, tz: str) -> str:
    day = when.astimezone(ZoneInfo(tz)).date().isoformat()
    if kind != "other":
        return f"{kind}-{day}"
    return f"{_slug(title)}-{currency.lower()}-{day}"


def _clean_value(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def parse_forex_factory(items: list[dict[str, Any]], cfg: Config) -> list[Event]:
    """Filter and group the raw Forex Factory items into events.

    Kept: configured currencies with configured impact, plus every item that
    maps to a known kind (euro-area flash CPI is only "Medium" there).
    Items of one release (e.g. payrolls, unemployment rate, earnings) are
    grouped into a single event with ``details``.
    """
    grouped: dict[str, Event] = {}
    primaries: set[str] = set()
    for item in items:
        currency = str(item.get("country", "")).upper()
        title = str(item.get("title", "")).strip()
        if currency not in cfg.calendar.currencies or not title:
            continue
        kind, primary = classify(title, currency)
        impact = str(item.get("impact", ""))
        if kind == "other" and impact not in cfg.calendar.impacts:
            continue
        try:
            when = datetime.fromisoformat(str(item["date"])).astimezone(UTC)
        except (KeyError, ValueError):
            log.warning("skipping calendar item with bad date: %r", title)
            continue
        eid = event_id(kind, title, currency, when, cfg.timezone)
        forecast, previous = _clean_value(item.get("forecast")), _clean_value(item.get("previous"))
        detail = EventDetail(
            name=title,
            forecast=forecast,
            previous=previous,
            actual=_clean_value(item.get("actual")),
        )
        existing = grouped.get(eid)
        if existing is None:
            grouped[eid] = Event(
                id=eid,
                title=title,
                kind=kind,
                currency=currency,
                impact=impact or "High",
                time=when,
                forecast=forecast,
                previous=previous,
                actual=detail.actual,
                source="forex_factory",
                details=[detail],
            )
            if primary:
                primaries.add(eid)
            continue
        if any(d.name == title for d in existing.details):
            continue  # the feed sometimes repeats items
        existing.details.append(detail)
        existing.time = min(existing.time, when)
        if impact == "High":
            existing.impact = "High"
        if primary and eid not in primaries:
            primaries.add(eid)
            existing.title, existing.forecast = title, forecast
            existing.previous, existing.actual = previous, detail.actual
    return sorted(grouped.values(), key=lambda e: e.time)


def fetch_forex_factory(cfg: Config, fetch=request_json) -> list[Event]:
    payload = fetch(cfg.calendar.forex_factory_url)
    if not isinstance(payload, list):
        raise HttpError("Forex Factory: unexpected response format")
    return parse_forex_factory(payload, cfg)


def _parse_time(value: Any) -> time:
    if isinstance(value, int):  # YAML reads 14:30 without quotes as sexagesimal 870
        return time(value // 60, value % 60)
    hours, minutes = str(value).strip().split(":")[:2]
    return time(int(hours), int(minutes))


def load_manual_events(path: Path, tz: str) -> list[Event]:
    """Read events.yaml. Times are local to ``tz`` (Europe/Berlin by default)."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    entries = raw.get("events", raw) if isinstance(raw, dict) else raw
    events: list[Event] = []
    for entry in entries or []:
        day = entry["date"]
        if not isinstance(day, date):
            day = date.fromisoformat(str(day))
        local = datetime.combine(day, _parse_time(entry.get("time", "00:00")), ZoneInfo(tz))
        kind = str(entry.get("kind", "other"))
        title = str(entry.get("title") or KIND_LABELS_DE.get(kind, kind))
        currency = str(entry.get("currency", "")).upper()
        events.append(
            Event(
                id=entry.get("id") or event_id(kind, title, currency, local, tz),
                title=title,
                kind=kind,
                currency=currency,
                impact=str(entry.get("impact", "High")),
                time=local.astimezone(UTC),
                forecast=_clean_value(entry.get("forecast")),
                previous=_clean_value(entry.get("previous")),
                actual=_clean_value(entry.get("actual")),
                notes=str(entry.get("notes", "") or ""),
                source="manual",
                details=[EventDetail(**d) for d in entry.get("details", []) or []],
            )
        )
    return sorted(events, key=lambda e: e.time)


def merge_events(manual: list[Event], feed: list[Event]) -> list[Event]:
    """Merge both sources by id; manual fields win, the feed fills the gaps."""
    merged: dict[str, Event] = {e.id: e.model_copy(deep=True) for e in feed}
    for event in manual:
        other = merged.get(event.id)
        if other is None:
            merged[event.id] = event.model_copy(deep=True)
            continue
        combined = event.model_copy(deep=True)
        combined.source = "manual+forex_factory"
        combined.forecast = event.forecast or other.forecast
        combined.previous = event.previous or other.previous
        combined.actual = event.actual or other.actual
        if not combined.details:
            combined.details = other.details
        merged[event.id] = combined
    return sorted(merged.values(), key=lambda e: e.time)


def collect_events(cfg: Config, fetch=request_json) -> tuple[list[Event], list[SourceStatus]]:
    """Load both sources, tolerate failures of either, return events and statuses."""
    statuses: list[SourceStatus] = []
    manual: list[Event] = []
    feed: list[Event] = []
    try:
        if cfg.events_path.exists():
            manual = load_manual_events(cfg.events_path, cfg.timezone)
            statuses.append(SourceStatus(name="events.yaml", ok=True, count=len(manual)))
        else:
            statuses.append(SourceStatus(name="events.yaml", ok=False, error="file not found"))
    except Exception as exc:  # a broken YAML must not stop the feed
        log.error("events.yaml could not be read: %s", exc)
        statuses.append(SourceStatus(name="events.yaml", ok=False, error=str(exc)[:200]))
    try:
        feed = fetch_forex_factory(cfg, fetch)
        statuses.append(SourceStatus(name="forex_factory", ok=True, count=len(feed)))
    except Exception as exc:
        log.error("Forex Factory calendar failed: %s", exc)
        statuses.append(SourceStatus(name="forex_factory", ok=False, error=str(exc)[:200]))
    return merge_events(manual, feed), statuses


def upcoming(events: list[Event], now: datetime, days: int = 14) -> list[Event]:
    end = now + timedelta(days=days)
    return [e for e in events if now <= e.time <= end]
