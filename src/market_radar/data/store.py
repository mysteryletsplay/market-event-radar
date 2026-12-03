"""SQLite storage for events, prices, scenarios, zones, outcomes and caches."""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from .calendar import Event
from .prices import COLUMNS, empty_frame

SCHEMA = """
CREATE TABLE IF NOT EXISTS prices (
    symbol TEXT NOT NULL, interval TEXT NOT NULL, ts TEXT NOT NULL,
    open REAL, high REAL, low REAL, close REAL, volume REAL,
    PRIMARY KEY (symbol, interval, ts)
);
CREATE TABLE IF NOT EXISTS events (
    id TEXT PRIMARY KEY, kind TEXT NOT NULL, time_utc TEXT NOT NULL,
    payload TEXT NOT NULL, updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_events_time ON events (time_utc);
CREATE TABLE IF NOT EXISTS scenarios (
    event_id TEXT NOT NULL, day TEXT NOT NULL, model TEXT, payload TEXT NOT NULL,
    cost_usd REAL DEFAULT 0, created_at TEXT NOT NULL,
    PRIMARY KEY (event_id, day)
);
CREATE TABLE IF NOT EXISTS ai_usage (
    day TEXT PRIMARY KEY, calls INTEGER DEFAULT 0, input_tokens INTEGER DEFAULT 0,
    output_tokens INTEGER DEFAULT 0, cost_usd REAL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS zones (
    symbol TEXT NOT NULL, day TEXT NOT NULL, payload TEXT NOT NULL,
    PRIMARY KEY (symbol, day)
);
CREATE TABLE IF NOT EXISTS snapshots (
    event_id TEXT NOT NULL, symbol TEXT NOT NULL, phase TEXT NOT NULL,
    ts TEXT NOT NULL, price REAL NOT NULL,
    PRIMARY KEY (event_id, symbol, phase)
);
CREATE TABLE IF NOT EXISTS outcomes (
    event_id TEXT PRIMARY KEY, payload TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS notifications (
    key TEXT PRIMARY KEY, sent_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY, value TEXT NOT NULL, updated_at TEXT NOT NULL
);
"""


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class Store:
    """Thin wrapper around one SQLite file. Safe to open from several threads."""

    def __init__(self, path: Path | str):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path, check_same_thread=False, timeout=30)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        self._conn.executescript(SCHEMA)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            try:
                yield self._conn
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

    # ---------------------------------------------------------------- prices
    def save_prices(self, symbol: str, interval: str, frame: pd.DataFrame) -> int:
        if frame.empty:
            return 0
        rows = [
            (symbol, interval, ts.isoformat(), *(float(v) for v in values))
            for ts, values in zip(frame.index, frame[COLUMNS].to_numpy(), strict=True)
        ]
        with self._tx() as conn:
            conn.executemany("INSERT OR REPLACE INTO prices VALUES (?,?,?,?,?,?,?,?)", rows)
        return len(rows)

    def load_prices(self, symbol: str, interval: str = "1d") -> pd.DataFrame:
        cur = self._conn.execute(
            "SELECT ts, open, high, low, close, volume FROM prices "
            "WHERE symbol=? AND interval=? ORDER BY ts",
            (symbol, interval),
        )
        rows = cur.fetchall()
        if not rows:
            return empty_frame()
        frame = pd.DataFrame([tuple(r) for r in rows], columns=["ts", *COLUMNS])
        frame["ts"] = pd.to_datetime(frame["ts"], utc=True)
        return frame.set_index("ts")

    def last_price(self, symbol: str, interval: str = "1d") -> tuple[datetime, float] | None:
        row = self._conn.execute(
            "SELECT ts, close FROM prices WHERE symbol=? AND interval=? ORDER BY ts DESC LIMIT 1",
            (symbol, interval),
        ).fetchone()
        return (datetime.fromisoformat(row["ts"]), float(row["close"])) if row else None

    # ---------------------------------------------------------------- events
    def upsert_events(self, events: list[Event]) -> None:
        """Insert or update events; an ``actual`` already stored is never lost."""
        with self._tx() as conn:
            for event in events:
                old = self.get_event(event.id)
                if old and old.actual and not event.actual:
                    event = event.model_copy(update={"actual": old.actual})
                conn.execute(
                    "INSERT OR REPLACE INTO events VALUES (?,?,?,?,?)",
                    (
                        event.id,
                        event.kind,
                        event.time.astimezone(UTC).isoformat(),
                        event.model_dump_json(),
                        _now(),
                    ),
                )

    def get_event(self, event_id: str) -> Event | None:
        row = self._conn.execute("SELECT payload FROM events WHERE id=?", (event_id,)).fetchone()
        return Event.model_validate_json(row["payload"]) if row else None

    def events_between(self, start: datetime, end: datetime) -> list[Event]:
        cur = self._conn.execute(
            "SELECT payload FROM events WHERE time_utc >= ? AND time_utc <= ? ORDER BY time_utc",
            (start.astimezone(UTC).isoformat(), end.astimezone(UTC).isoformat()),
        )
        return [Event.model_validate_json(r["payload"]) for r in cur.fetchall()]

    # ------------------------------------------------------------- scenarios
    def save_scenarios(
        self, event_id: str, day: str, model: str, payload: dict[str, Any], cost_usd: float
    ) -> None:
        with self._tx() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO scenarios VALUES (?,?,?,?,?,?)",
                (event_id, day, model, json.dumps(payload, ensure_ascii=False), cost_usd, _now()),
            )

    def get_scenarios(self, event_id: str, day: str | None = None) -> dict[str, Any] | None:
        """Scenarios of ``day``, or the most recent ones when ``day`` is None."""
        if day:
            row = self._conn.execute(
                "SELECT payload FROM scenarios WHERE event_id=? AND day=?", (event_id, day)
            ).fetchone()
        else:
            row = self._conn.execute(
                "SELECT payload FROM scenarios WHERE event_id=? ORDER BY day DESC LIMIT 1",
                (event_id,),
            ).fetchone()
        return json.loads(row["payload"]) if row else None

    def add_ai_usage(self, day: str, input_tokens: int, output_tokens: int, cost: float) -> None:
        with self._tx() as conn:
            conn.execute(
                "INSERT INTO ai_usage (day, calls, input_tokens, output_tokens, cost_usd) "
                "VALUES (?,1,?,?,?) ON CONFLICT(day) DO UPDATE SET calls=calls+1, "
                "input_tokens=input_tokens+excluded.input_tokens, "
                "output_tokens=output_tokens+excluded.output_tokens, "
                "cost_usd=cost_usd+excluded.cost_usd",
                (day, input_tokens, output_tokens, cost),
            )

    def ai_cost(self, day: str) -> float:
        row = self._conn.execute("SELECT cost_usd FROM ai_usage WHERE day=?", (day,)).fetchone()
        return float(row["cost_usd"]) if row else 0.0

    # ----------------------------------------------------------------- zones
    def save_zones(self, symbol: str, day: str, payload: dict[str, Any]) -> None:
        with self._tx() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO zones VALUES (?,?,?)",
                (symbol, day, json.dumps(payload, ensure_ascii=False)),
            )

    def get_zones(self, symbol: str, day: str | None = None) -> dict[str, Any] | None:
        if day:
            row = self._conn.execute(
                "SELECT payload FROM zones WHERE symbol=? AND day=?", (symbol, day)
            ).fetchone()
        else:
            row = self._conn.execute(
                "SELECT payload FROM zones WHERE symbol=? ORDER BY day DESC LIMIT 1", (symbol,)
            ).fetchone()
        return json.loads(row["payload"]) if row else None

    def get_zones_before(self, symbol: str, day: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT payload FROM zones WHERE symbol=? AND day<? ORDER BY day DESC LIMIT 1",
            (symbol, day),
        ).fetchone()
        return json.loads(row["payload"]) if row else None

    # ------------------------------------------------- snapshots & outcomes
    def save_snapshot(
        self, event_id: str, symbol: str, phase: str, ts: datetime, price: float
    ) -> None:
        with self._tx() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO snapshots VALUES (?,?,?,?,?)",
                (event_id, symbol, phase, ts.astimezone(UTC).isoformat(), price),
            )

    def get_snapshots(self, event_id: str) -> dict[str, dict[str, float]]:
        """Return ``{symbol: {"before": price, "after": price}}``."""
        out: dict[str, dict[str, float]] = {}
        for row in self._conn.execute(
            "SELECT symbol, phase, price FROM snapshots WHERE event_id=?", (event_id,)
        ):
            out.setdefault(row["symbol"], {})[row["phase"]] = float(row["price"])
        return out

    def save_outcome(self, event_id: str, payload: dict[str, Any]) -> None:
        with self._tx() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO outcomes VALUES (?,?,?)",
                (event_id, json.dumps(payload, ensure_ascii=False), _now()),
            )

    def get_outcome(self, event_id: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT payload FROM outcomes WHERE event_id=?", (event_id,)
        ).fetchone()
        return json.loads(row["payload"]) if row else None

    # ---------------------------------------------------------- notifications
    def mark_notified(self, key: str) -> bool:
        """Record a notification key. Returns False if it was already sent."""
        with self._tx() as conn:
            cur = conn.execute(
                "INSERT OR IGNORE INTO notifications VALUES (?,?)", (key, _now())
            )
            return cur.rowcount == 1

    def was_notified(self, key: str) -> bool:
        row = self._conn.execute("SELECT 1 FROM notifications WHERE key=?", (key,)).fetchone()
        return row is not None

    # ------------------------------------------------------------------ meta
    def set_meta(self, key: str, value: Any) -> None:
        with self._tx() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO meta VALUES (?,?,?)",
                (key, json.dumps(value, ensure_ascii=False, default=str), _now()),
            )

    def get_meta(self, key: str, default: Any = None) -> Any:
        row = self._conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return json.loads(row["value"]) if row else default

    def meta_updated_at(self, key: str) -> datetime | None:
        row = self._conn.execute("SELECT updated_at FROM meta WHERE key=?", (key,)).fetchone()
        return datetime.fromisoformat(row["updated_at"]) if row else None
