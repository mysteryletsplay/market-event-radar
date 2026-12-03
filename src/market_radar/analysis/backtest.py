"""Historical event reaction: how much did instruments move on past event days?"""

from __future__ import annotations

import logging
from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import yaml
from pydantic import BaseModel, Field

from ..config import Config, Instrument
from ..data.calendar import BACKTEST_KINDS, KIND_LABELS_DE
from ..data.store import Store

log = logging.getLogger(__name__)

HISTORY_FILE = "event_history.yaml"
# Local release timezone per kind, to turn stored events into a trading date.
_KIND_TZ = {
    "fomc": "America/New_York",
    "nfp": "America/New_York",
    "us_cpi": "America/New_York",
    "ecb": "Europe/Berlin",
    "ez_cpi": "Europe/Berlin",
}


class DayMove(BaseModel):
    date: str
    range_pct: float
    change_pct: float


class ReactionStats(BaseModel):
    symbol: str
    name: str
    n: int
    next_day: bool = False  # measured on the following session (Fed vs. European indices)
    median_range_pct: float | None = None
    max_range_pct: float | None = None
    median_abs_change_pct: float | None = None
    max_abs_change_pct: float | None = None
    up_share_pct: float | None = None
    normal_median_range_pct: float | None = None
    normal_median_abs_change_pct: float | None = None
    range_ratio: float | None = None  # event-day range versus a normal day
    recent: list[DayMove] = Field(default_factory=list)


class BacktestResult(BaseModel):
    kind: str
    label: str
    lookback_years: int
    n_events: int
    computed_on: str
    rows: list[ReactionStats]


def use_next_day(kind: str, inst: Instrument) -> bool:
    """The Fed decides after the Xetra close, so European indices react a day later."""
    return kind == "fomc" and inst.region == "eu"


def load_event_dates(cfg: Config, store: Store | None, kind: str, today: date) -> list[date]:
    """Past dates of ``kind``: event_history.yaml plus events already stored in SQLite."""
    dates: set[date] = set()
    path = cfg.path(HISTORY_FILE)
    if path.exists():
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        for value in raw.get(kind, []) or []:
            dates.add(value if isinstance(value, date) else date.fromisoformat(str(value)))
    if store is not None:
        start = datetime(2000, 1, 1, tzinfo=UTC)
        for event in store.events_between(start, datetime.now(UTC)):
            if event.kind == kind:
                dates.add(event.time.astimezone(ZoneInfo(_KIND_TZ[kind])).date())
    first = today - timedelta(days=366 * cfg.backtest.lookback_years)
    return sorted(d for d in dates if first <= d < today)


def day_moves(daily: pd.DataFrame, dates: list[date], next_day: bool) -> list[DayMove]:
    """Range and close-to-close change of the session belonging to each event date."""
    if daily.empty:
        return []
    bar_dates = [ts.date() for ts in daily.index]
    out: list[DayMove] = []
    for day in dates:
        # First session on/after the date (holiday -> next session); next_day: strictly after.
        pos = next(
            (i for i, d in enumerate(bar_dates) if (d > day if next_day else d >= day)), None
        )
        if pos is None or pos == 0 or (bar_dates[pos] - day).days > 4:
            continue
        prev_close = float(daily["close"].iloc[pos - 1])
        bar = daily.iloc[pos]
        out.append(
            DayMove(
                date=bar_dates[pos].isoformat(),
                range_pct=float((bar["high"] - bar["low"]) / prev_close * 100),
                change_pct=float((bar["close"] / prev_close - 1) * 100),
            )
        )
    return out


def reaction_stats(
    inst: Instrument, daily: pd.DataFrame, dates: list[date], kind: str, window_start: date
) -> ReactionStats:
    next_day = use_next_day(kind, inst)
    moves = day_moves(daily, dates, next_day)
    stats = ReactionStats(symbol=inst.symbol, name=inst.name, n=len(moves), next_day=next_day)
    if not moves:
        return stats
    ranges = pd.Series([m.range_pct for m in moves])
    changes = pd.Series([m.change_pct for m in moves])
    stats.median_range_pct = float(ranges.median())
    stats.max_range_pct = float(ranges.max())
    stats.median_abs_change_pct = float(changes.abs().median())
    stats.max_abs_change_pct = float(changes.abs().max())
    stats.up_share_pct = float((changes > 0).mean() * 100)
    stats.recent = moves[-3:]

    window = daily[daily.index.date >= window_start]
    prev_close = daily["close"].shift(1).reindex(window.index)
    event_days = {m.date for m in moves}
    normal = ~pd.Index([ts.date().isoformat() for ts in window.index]).isin(event_days)
    normal_range = ((window["high"] - window["low"]) / prev_close * 100)[normal].dropna()
    normal_change = ((window["close"] / prev_close - 1) * 100)[normal].dropna()
    if len(normal_range) >= 20:
        stats.normal_median_range_pct = float(normal_range.median())
        stats.normal_median_abs_change_pct = float(normal_change.abs().median())
        if stats.normal_median_range_pct > 0:
            stats.range_ratio = stats.median_range_pct / stats.normal_median_range_pct
    return stats


def run_backtest(
    cfg: Config, store: Store, kind: str, *, today: date | None = None, force: bool = False
) -> BacktestResult:
    """Evaluate the last ``lookback_years`` for one event kind. Cached per day."""
    if kind not in BACKTEST_KINDS:
        raise ValueError(f"unknown event kind '{kind}', expected one of {BACKTEST_KINDS}")
    today = today or datetime.now(ZoneInfo(cfg.timezone)).date()
    cache_key = f"backtest:{kind}"
    cached = store.get_meta(cache_key)
    if cached and not force and cached.get("computed_on") == today.isoformat():
        return BacktestResult.model_validate(cached)
    dates = load_event_dates(cfg, store, kind, today)
    window_start = today - timedelta(days=366 * cfg.backtest.lookback_years)
    rows = [
        reaction_stats(inst, store.load_prices(inst.symbol, "1d"), dates, kind, window_start)
        for inst in cfg.instruments
    ]
    result = BacktestResult(
        kind=kind,
        label=KIND_LABELS_DE[kind],
        lookback_years=cfg.backtest.lookback_years,
        n_events=len(dates),
        computed_on=today.isoformat(),
        rows=rows,
    )
    store.set_meta(cache_key, result.model_dump(mode="json"))
    return result


def format_backtest(result: BacktestResult) -> str:
    from ..fmt import pct

    lines = [
        f"{result.label}: {result.n_events} Termine in {result.lookback_years} Jahren "
        f"(Stand {result.computed_on})",
        f"{'Instrument':<20}{'n':>3} {'Spanne Med.':>12} {'Spanne Max':>11} "
        f"{'|Schluss| Med.':>15} {'Max':>8} {'normal':>8} {'Faktor':>7}",
    ]
    for row in result.rows:
        if not row.n:
            lines.append(f"{row.name:<20}{0:>3}  keine Daten")
            continue
        ratio = f"{row.range_ratio:.2f}x".replace(".", ",") if row.range_ratio else "–"
        lines.append(
            f"{row.name[:19] + ('*' if row.next_day else ''):<20}{row.n:>3} "
            f"{pct(row.median_range_pct, sign=False):>12} {pct(row.max_range_pct, sign=False):>11} "
            f"{pct(row.median_abs_change_pct, sign=False):>15} "
            f"{pct(row.max_abs_change_pct, sign=False):>8} "
            f"{pct(row.normal_median_range_pct, sign=False):>8} {ratio:>7}"
        )
    lines.append(
        "* Folgetag (Entscheid fällt nach Xetra-Schluss). 'normal' = Median-Spanne ohne Termin."
    )
    lines.append("Vergangene Reaktionen sind keine Prognose. Keine Anlageberatung.")
    return "\n".join(lines)
