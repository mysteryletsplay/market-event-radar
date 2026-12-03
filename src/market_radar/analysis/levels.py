"""Multi-year highs and lows: all-time, yearly, cycle pivots, role reversals, round numbers."""

from __future__ import annotations

import math

import pandas as pd
from pydantic import BaseModel

from .zigzag import Pivot

WEIGHTS = {
    "ath": 3.0,
    "atl": 3.0,
    "cycle_high": 3.0,
    "cycle_low": 3.0,
    "sma200w": 3.0,
    "role_reversal": 2.5,
    "year_high": 2.0,
    "year_low": 2.0,
    "sma200d": 2.0,
    "round": 0.5,
}


class HistLevel(BaseModel):
    name: str
    kind: str
    price: float  # from bar highs / lows (or a computed value)
    close_price: float | None = None  # the same extreme measured on closes
    date: str | None = None
    weight: float = 1.0
    distance_pct: float | None = None  # distance from the current price in percent


def _day(ts) -> str:
    return pd.Timestamp(ts).date().isoformat()


def all_time_levels(daily: pd.DataFrame) -> list[HistLevel]:
    hi, lo = daily["high"].idxmax(), daily["low"].idxmin()
    return [
        HistLevel(
            name="Allzeithoch",
            kind="ath",
            price=float(daily["high"].max()),
            close_price=float(daily["close"].max()),
            date=_day(hi),
            weight=WEIGHTS["ath"],
        ),
        HistLevel(
            name="Allzeittief (seit Datenbeginn)",
            kind="atl",
            price=float(daily["low"].min()),
            close_price=float(daily["close"].min()),
            date=_day(lo),
            weight=WEIGHTS["atl"],
        ),
    ]


def yearly_levels(daily: pd.DataFrame, years: int = 6) -> list[HistLevel]:
    """Highs and lows of the last ``years`` calendar years (current year included)."""
    out: list[HistLevel] = []
    last_year = daily.index[-1].year
    for year in range(last_year - years + 1, last_year + 1):
        part = daily[daily.index.year == year]
        if part.empty:
            continue
        suffix = " (laufend)" if year == last_year else ""
        out.append(
            HistLevel(
                name=f"Jahreshoch {year}{suffix}",
                kind="year_high",
                price=float(part["high"].max()),
                close_price=float(part["close"].max()),
                date=_day(part["high"].idxmax()),
                weight=WEIGHTS["year_high"],
            )
        )
        out.append(
            HistLevel(
                name=f"Jahrestief {year}{suffix}",
                kind="year_low",
                price=float(part["low"].min()),
                close_price=float(part["close"].min()),
                date=_day(part["low"].idxmin()),
                weight=WEIGHTS["year_low"],
            )
        )
    return out


def cycle_levels(weekly_pivots: list[Pivot], keep: int = 10) -> list[HistLevel]:
    """Large swing points of the weekly chart (confirmed pivots only)."""
    out = []
    for pivot in [p for p in weekly_pivots if p.confirmed][-keep:]:
        high = pivot.kind == "H"
        out.append(
            HistLevel(
                name=f"Zyklus{'hoch' if high else 'tief'} {pivot.date[:7]}",
                kind="cycle_high" if high else "cycle_low",
                price=pivot.price,
                date=pivot.date,
                weight=WEIGHTS["cycle_high"],
            )
        )
    return out


def role_reversal_levels(
    daily: pd.DataFrame, pivots: list[Pivot], tolerance_pct: float
) -> list[HistLevel]:
    """Former highs that later held as support, and former lows that became resistance."""
    tol = tolerance_pct / 100.0
    confirmed = [p for p in pivots if p.confirmed]
    closes = daily["close"].to_numpy()
    out: list[HistLevel] = []
    seen: set[int] = set()
    for i, old in enumerate(confirmed):
        for later in confirmed[i + 2 :]:
            if later.kind == old.kind or abs(later.price / old.price - 1) > tol:
                continue
            between = closes[old.idx + 1 : later.idx]
            if between.size == 0:
                continue
            if old.kind == "H" and between.max() > old.price * (1 + tol):
                name = f"Früheres Hoch {old.date} hielt als Unterstützung ({later.date})"
            elif old.kind == "L" and between.min() < old.price * (1 - tol):
                name = f"Früheres Tief {old.date} wurde Widerstand ({later.date})"
            else:
                continue
            if old.idx not in seen:
                seen.add(old.idx)
                out.append(
                    HistLevel(
                        name=name,
                        kind="role_reversal",
                        price=old.price,
                        date=old.date,
                        weight=WEIGHTS["role_reversal"],
                    )
                )
            break
    return out


def moving_average_levels(daily: pd.DataFrame, weekly: pd.DataFrame) -> list[HistLevel]:
    out = []
    if len(daily) >= 200:
        out.append(
            HistLevel(
                name="200-Tage-Linie",
                kind="sma200d",
                price=float(daily["close"].tail(200).mean()),
                date=_day(daily.index[-1]),
                weight=WEIGHTS["sma200d"],
            )
        )
    if len(weekly) >= 200:
        out.append(
            HistLevel(
                name="200-Wochen-Linie",
                kind="sma200w",
                price=float(weekly["close"].tail(200).mean()),
                date=_day(weekly.index[-1]),
                weight=WEIGHTS["sma200w"],
            )
        )
    return out


def round_levels(price: float, span: float = 0.35) -> list[HistLevel]:
    """Round numbers near the price. Extra information only (tiny weight)."""
    if price <= 0:
        return []
    step = 10 ** math.floor(math.log10(price)) / 2
    first = math.ceil(price * (1 - span) / step)
    last = math.floor(price * (1 + span) / step)
    return [
        HistLevel(
            name=f"Runde Marke {n * step:,.10g}".replace(",", "."),
            kind="round",
            price=n * step,
            weight=WEIGHTS["round"],
        )
        for n in range(first, last + 1)
        if n > 0
    ]


def historical_levels(
    daily: pd.DataFrame,
    weekly: pd.DataFrame,
    weekly_pivots: list[Pivot],
    daily_pivots: list[Pivot],
    tolerance_pct: float,
    years: int = 6,
) -> list[HistLevel]:
    """All historical levels with their distance to the last close, sorted by price."""
    if daily.empty:
        return []
    price = float(daily["close"].iloc[-1])
    levels = (
        all_time_levels(daily)
        + yearly_levels(daily, years)
        + cycle_levels(weekly_pivots)
        + role_reversal_levels(daily, daily_pivots, tolerance_pct)
        + moving_average_levels(daily, weekly)
        + round_levels(price)
    )
    for level in levels:
        level.distance_pct = (level.price / price - 1) * 100
    return sorted(levels, key=lambda lv: lv.price, reverse=True)
