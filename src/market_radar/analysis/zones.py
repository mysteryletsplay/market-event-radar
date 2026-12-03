"""Zone engine: confluence of Fibonacci levels and historical price levels.

All candidate levels (Fibonacci retracements/targets from every timeframe,
multi-year highs/lows, cycle pivots, 200-day/200-week averages) are merged
into ZONES when they lie within a tolerance. A zone's score is the summed
weight of its levels. Zones are scenarios, not forecasts or advice.
"""

from __future__ import annotations

import math

import pandas as pd
from pydantic import BaseModel, Field

from ..config import Config, Instrument
from ..data.prices import divide_series, to_weekly
from ..fmt import num, pct
from . import volatility as vol
from .elliott import ElliottResult, TimeWindow, analyze, needs_log
from .levels import HistLevel, historical_levels
from .zigzag import Pivot, zigzag

FIB_WEIGHT = {"weekly": 3.0, "daily": 2.0, "intraday": 1.0}
TF_LABEL = {"weekly": "Wochen", "daily": "Tages", "intraday": "Intraday"}
SWING_RATIOS = (0.382, 0.5, 0.618, 0.786, 0.886)
MIN_ZONE_SCORE = 2.0
ENTRY_HINT = (
    "Gestaffelter Einstieg als Denkmodell: 1/3 an Zone 1, 1/3 an Zone 2, 1/3 erst nach "
    "Bestätigung. Szenario, keine Prognose und keine Anlageberatung."
)


class Candidate(BaseModel):
    name: str
    price: float
    weight: float
    source: str  # "fib_weekly" | "fib_daily" | "fib_intraday" | "hist" | "manual"


class Zone(BaseModel):
    low: float
    high: float
    mid: float
    score: float
    strength: str  # "schwach" | "mittel" | "stark" | "sehr stark"
    levels: list[Candidate]
    distance_pct: float  # from the current price to the nearest zone edge
    side: str  # "below" | "above" | "at"
    label: str = ""  # "1. Zone" | "2. Zone" | "Extremzone" | "Ziel 1" ...
    role: str = ""  # "buy" | "target" | "support" | "resistance"
    change: str = ""  # "neu" | "angepasst" | "unverändert" (versus the previous day)
    mid_other: float | None = None  # mid in the other currency (crypto)
    position_value: float | None = None  # value of the configured holding at this zone
    manual: bool = False

    @property
    def description(self) -> str:
        return " + ".join(c.name for c in sorted(self.levels, key=lambda c: -c.weight))


class TradePlan(BaseModel):
    """Long / short / wait logic for stocks, ETFs and FX. Scenario, not advice."""

    bias: str  # "long" | "short" | "abwarten"
    context: str
    zone_name: str
    zone_low: float
    zone_high: float
    long_trigger: str
    short_trigger: str
    stop_long: float
    stop_short: float
    reason: str


class ZoneReport(BaseModel):
    symbol: str
    name: str
    kind: str
    date: str
    price: float
    currency: str = "EUR"
    other_currency: str | None = None
    price_other: float | None = None
    fx_rate: float | None = None  # EURUSD
    change_1d_pct: float | None = None
    change_7d_pct: float | None = None
    atr: float | None = None
    atr_pct: float | None = None
    elliott: dict[str, ElliottResult] = Field(default_factory=dict)
    reading: str = ""  # current Elliott reading, one line
    levels: list[HistLevel] = Field(default_factory=list)
    zones: list[Zone] = Field(default_factory=list)  # every zone, sorted by price desc
    buy_zones: list[Zone] = Field(default_factory=list)
    target_zones: list[Zone] = Field(default_factory=list)
    invalidation: float | None = None
    invalidation_note: str = ""
    confirmation: float | None = None
    confirmation_note: str = ""
    time_window: list[str] = Field(default_factory=list)  # [from, to] ISO dates
    time_window_note: str = ""
    entry_hint: str = ""
    trade_plan: TradePlan | None = None
    corr_btc_30: float | None = None
    corr_btc_90: float | None = None
    position_units: float | None = None
    nearest_buy_distance_pct: float | None = None


# --------------------------------------------------------------- candidates
def _swing_levels(a: Pivot, b: Pivot, timeframe: str, label: str) -> list[Candidate]:
    """Retracements of the swing a -> b (log scale when the move exceeds 30 %)."""
    log = needs_log([a.price, b.price])
    va, vb = (math.log(a.price), math.log(b.price)) if log else (a.price, b.price)
    out = []
    for ratio in SWING_RATIOS:
        value = vb - ratio * (vb - va)
        out.append(
            Candidate(
                name=f"{TF_LABEL[timeframe]}-Fib {ratio:.3f}".replace(".", ",") + f" ({label})",
                price=math.exp(value) if log else value,
                weight=FIB_WEIGHT[timeframe],
                source=f"fib_{timeframe}",
            )
        )
    return out


def fib_candidates(result: ElliottResult) -> list[Candidate]:
    """Fibonacci candidates of one timeframe: main count plus plain swing retracements."""
    tf, pivots = result.timeframe, result.pivots
    out: list[Candidate] = []
    primary = result.primary
    if primary:
        for level in primary.targets + primary.retracements:
            out.append(
                Candidate(
                    name=f"{TF_LABEL[tf]}: {level.name}",
                    price=level.price,
                    weight=FIB_WEIGHT[tf],
                    source=f"fib_{tf}",
                )
            )
    if len(pivots) >= 2:
        a, b = pivots[-2], pivots[-1]
        direction = "Abwärtsschub" if b.price < a.price else "Aufwärtsschub"
        out += _swing_levels(a, b, tf, f"letzter {direction} {a.date[:7]}→{b.date[:7]}")
    if tf == "weekly" and len(pivots) >= 3:
        # The big picture: lowest pivot low before the highest pivot high.
        recent = pivots[-9:]
        top = max((p for p in recent if p.kind == "H"), key=lambda p: p.price, default=None)
        if top:
            before = [p for p in recent if p.kind == "L" and p.idx < top.idx]
            if before:
                bottom = min(before, key=lambda p: p.price)
                out += _swing_levels(bottom, top, tf, f"Zyklus {bottom.date[:7]}→{top.date[:7]}")
    return [c for c in out if c.price > 0]


def hist_candidates(levels: list[HistLevel]) -> list[Candidate]:
    return [
        Candidate(name=lv.name, price=lv.price, weight=lv.weight, source="hist") for lv in levels
    ]


# ------------------------------------------------------------------ zones
def _strength(score: float) -> str:
    if score >= 8:
        return "sehr stark"
    if score >= 5:
        return "stark"
    return "mittel" if score >= 3 else "schwach"


def build_zones(candidates: list[Candidate], price: float, tolerance_pct: float) -> list[Zone]:
    """Cluster levels within ``tolerance_pct`` and score each cluster."""
    tol = tolerance_pct / 100.0
    ordered = sorted((c for c in candidates if c.price > 0), key=lambda c: c.price)
    clusters: list[list[Candidate]] = []
    for cand in ordered:
        if clusters and cand.price <= clusters[-1][0].price * (1 + tol):
            clusters[-1].append(cand)
        else:
            clusters.append([cand])
    zones: list[Zone] = []
    for members in clusters:
        unique: dict[str, Candidate] = {}
        for member in members:  # the same level may arrive from two readings
            key = f"{member.source}:{member.price:.6g}"
            if key not in unique or unique[key].weight < member.weight:
                unique[key] = member
        members = list(unique.values())
        score = sum(m.weight for m in members)
        if score < MIN_ZONE_SCORE:
            continue
        low, high = min(m.price for m in members), max(m.price for m in members)
        pad = low * tol / 4
        if high - low < 2 * pad:
            low, high = low - pad, high + pad
        if low <= price <= high:
            side, distance = "at", 0.0
        elif high < price:
            side, distance = "below", (high / price - 1) * 100
        else:
            side, distance = "above", (low / price - 1) * 100
        zones.append(
            Zone(
                low=low,
                high=high,
                mid=(low + high) / 2,
                score=round(score, 1),
                strength=_strength(score),
                levels=members,
                distance_pct=distance,
                side=side,
            )
        )
    return sorted(zones, key=lambda z: z.mid, reverse=True)


def pick_buy_zones(
    zones: list[Zone], tolerance_pct: float, max_depth_pct: float = 75.0
) -> list[Zone]:
    """Pick zone 1, zone 2 and the extreme zone below the price.

    Zone 1 is the strongest zone close below the price (medium strength or
    better), zone 2 the next one clearly below it, and the extreme zone the
    strongest zone well below zone 2.
    """
    tol = tolerance_pct / 100.0
    below = [z for z in zones if z.side in ("below", "at") and z.distance_pct >= -max_depth_pct]
    below.sort(key=lambda z: z.mid, reverse=True)
    solid = [z for z in below if z.score >= 3] or below

    def strongest_near_top(pool: list[Zone]) -> Zone | None:
        """Neighbouring zones compete: take the strongest within 2x tolerance of the nearest."""
        if not pool:
            return None
        band = [z for z in pool if z.mid >= pool[0].mid * (1 - 2 * tol)]
        return max(band, key=lambda z: (z.score, z.mid))

    picked: list[Zone] = []
    first = strongest_near_top(solid)
    if first:
        picked.append(first)
        second = strongest_near_top([z for z in solid if z.mid <= first.mid * (1 - 2 * tol)])
        if second:
            picked.append(second)
            deep = [z for z in solid if z.mid <= second.mid * (1 - 4 * tol)]
            if deep:
                picked.append(max(deep, key=lambda z: (z.score, z.mid)))
    picked = [z.model_copy(deep=True) for z in picked]
    for zone, label in zip(picked, ("1. Zone", "2. Zone", "Extremzone"), strict=False):
        zone.label, zone.role = label, "buy"
    return picked


def pick_target_zones(zones: list[Zone], count: int = 3, max_pct: float = 150.0) -> list[Zone]:
    above = [z for z in zones if z.side == "above" and z.distance_pct <= max_pct]
    above.sort(key=lambda z: z.mid)
    picked = [z.model_copy(deep=True) for z in above[:count]]
    for i, zone in enumerate(picked, start=1):
        zone.label, zone.role = f"Ziel {i}", "target"
    return picked


def manual_zones(cfg: Config, symbol: str, price: float) -> list[Zone]:
    out = []
    for mz in cfg.manual_zones:
        if mz.symbol != symbol:
            continue
        low, high = sorted((mz.low, mz.high))
        if low <= price <= high:
            side, distance = "at", 0.0
        elif high < price:
            side, distance = "below", (high / price - 1) * 100
        else:
            side, distance = "above", (low / price - 1) * 100
        name = f"Manuelle Zone{': ' + mz.note if mz.note else ''}"
        out.append(
            Zone(
                low=low,
                high=high,
                mid=(low + high) / 2,
                score=3.0,
                strength="manuell",
                levels=[Candidate(name=name, price=(low + high) / 2, weight=3.0, source="manual")],
                distance_pct=distance,
                side=side,
                label="Manuell",
                role=mz.side,
                manual=True,
            )
        )
    return out


def mark_changes(zones: list[Zone], previous: list[dict] | None, tolerance_pct: float) -> None:
    """Flag each zone as new / adjusted / unchanged versus the previous day's zones."""
    if previous is None:
        return
    for zone in zones:
        match = next(
            (p for p in previous if abs(p["mid"] / zone.mid - 1) * 100 <= tolerance_pct), None
        )
        if match is None:
            zone.change = "neu"
        elif abs(match["mid"] / zone.mid - 1) < 0.0025 and match["score"] == zone.score:
            zone.change = "unverändert"
        else:
            zone.change = "angepasst"


# ------------------------------------------------------------- trade plan
def build_trade_plan(daily: pd.DataFrame, pivots: list[Pivot]) -> TradePlan | None:
    """Long/short/wait logic around the 61.8-78.6 % retracement of the last swing."""
    if len(pivots) < 3 or len(daily) < 3:
        return None
    before, start, last = pivots[-3], pivots[-2], pivots[-1]
    close = float(daily["close"].iloc[-1])
    prev_low, prev_high = float(daily["low"].iloc[-2]), float(daily["high"].iloc[-2])
    recent_high, recent_low = float(daily["high"].tail(3).max()), float(daily["low"].tail(3).min())

    if last.kind == "H":  # rally from ``start`` (low); ``before`` is the previous high
        if close < before.price:
            span = before.price - start.price
            lo, hi = start.price + 0.618 * span, start.price + 0.786 * span
            touched = recent_high >= lo
            if touched and close < prev_low:
                bias, reason = (
                    "short",
                    "Abprallen an der Widerstandszone und Schluss unter Vortagestief",
                )
            else:
                bias, reason = "abwarten", "weder Ausbruch über das Hoch noch bestätigtes Abprallen"
            return TradePlan(
                bias=bias,
                context=f"Erholung nach Korrektur {before.date} → {start.date}",
                zone_name="Widerstandszone (61,8–78,6 % der letzten Korrektur)",
                zone_low=lo,
                zone_high=hi,
                long_trigger=f"Tagesschluss über dem Hoch {num(before.price)}",
                short_trigger=(
                    f"Abprallen an der Zone + Tagesschluss unter Vortagestief ({num(prev_low)})"
                ),
                stop_long=start.price,
                stop_short=before.price,
                reason=reason,
            )
        span = last.price - start.price
        return TradePlan(
            bias="long",
            context=f"Aufwärtstrend, Ausbruch über das Hoch vom {before.date} bestätigt",
            zone_name="Unterstützungszone (38,2–61,8 % des letzten Anstiegs)",
            zone_low=last.price - 0.618 * span,
            zone_high=last.price - 0.382 * span,
            long_trigger=f"Trend intakt über {num(before.price)}; Rücksetzer in die Zone",
            short_trigger=f"Tagesschluss unter {num(start.price)} (letztes Tief)",
            stop_long=start.price,
            stop_short=last.price,
            reason="Schluss über dem letzten Hoch",
        )

    # last.kind == "L": decline from ``start`` (high); ``before`` is the previous low
    if close > before.price:
        span = start.price - before.price
        lo, hi = start.price - 0.786 * span, start.price - 0.618 * span
        touched = recent_low <= hi
        if touched and close > prev_high:
            bias, reason = (
                "long",
                "Abprallen an der Unterstützungszone und Schluss über Vortageshoch",
            )
        else:
            bias, reason = "abwarten", "weder Bruch des Tiefs noch bestätigtes Abprallen"
        return TradePlan(
            bias=bias,
            context=f"Rücksetzer nach Anstieg {before.date} → {start.date}",
            zone_name="Unterstützungszone (61,8–78,6 % des letzten Anstiegs)",
            zone_low=lo,
            zone_high=hi,
            long_trigger=(
                f"Abprallen an der Zone + Tagesschluss über Vortageshoch ({num(prev_high)})"
            ),
            short_trigger=f"Tagesschluss unter dem Tief {num(before.price)}",
            stop_long=before.price,
            stop_short=start.price,
            reason=reason,
        )
    span = start.price - last.price
    return TradePlan(
        bias="short",
        context=f"Abwärtstrend, Bruch des Tiefs vom {before.date} bestätigt",
        zone_name="Widerstandszone (38,2–61,8 % des letzten Abwärtsschubs)",
        zone_low=last.price + 0.382 * span,
        zone_high=last.price + 0.618 * span,
        long_trigger=f"Tagesschluss über {num(start.price)} (letztes Hoch)",
        short_trigger=f"Trend intakt unter {num(before.price)}; Erholung in die Zone",
        stop_long=last.price,
        stop_short=start.price,
        reason="Schluss unter dem letzten Tief",
    )


# ----------------------------------------------------------------- report
def _confirmation(daily: pd.DataFrame, pct: float, price: float) -> tuple[float, str] | None:
    """Last confirmed swing high above the price on a finer ZigZag."""
    highs = [p for p in zigzag(daily, pct / 2) if p.kind == "H" and p.confirmed and p.price > price]
    if not highs:
        return None
    pivot = highs[-1]
    return pivot.price, f"Tagesschluss über dem letzten Zwischenhoch vom {pivot.date}"


def _time_window(windows: list[TimeWindow], today: str) -> tuple[list[str], str]:
    if len(windows) < 2:
        return [], ""
    start, end = windows[0].date, windows[-1].date
    if end < today:
        return [], ""
    return [max(start, today), end], f"0,618–1,618 × {windows[0].reference}"


def analyze_instrument(
    cfg: Config,
    inst: Instrument,
    daily: pd.DataFrame,
    *,
    fx: pd.DataFrame | None = None,
    btc: pd.DataFrame | None = None,
    intraday: pd.DataFrame | None = None,
    previous: dict | None = None,
) -> ZoneReport:
    """Full analysis of one instrument: Elliott per timeframe, levels, zones, plan."""
    if len(daily) < 30:
        raise ValueError(f"not enough history for {inst.symbol}")
    if inst.is_crypto and cfg.base_currency == "USD" and fx is not None and not fx.empty:
        inverse = fx.copy()
        inverse["close"] = 1 / fx["close"]
        daily = divide_series(daily, inverse)  # EUR price * EURUSD = USD price
    weekly = to_weekly(daily)
    price = float(daily["close"].iloc[-1])
    today = daily.index[-1].date().isoformat()

    elliott = {
        "weekly": analyze(zigzag(weekly, inst.zigzag_weekly_pct), "weekly", inst.zigzag_weekly_pct),
        "daily": analyze(zigzag(daily, inst.zigzag_daily_pct), "daily", inst.zigzag_daily_pct),
    }
    if intraday is not None and len(intraday) > 50:
        pct = inst.zigzag_daily_pct / 3
        elliott["intraday"] = analyze(zigzag(intraday, pct), "intraday", pct)

    levels = historical_levels(
        daily,
        weekly,
        elliott["weekly"].pivots,
        elliott["daily"].pivots,
        inst.zone_tolerance_pct,
    )
    candidates = hist_candidates(levels)
    for result in elliott.values():
        candidates += fib_candidates(result)
    zones = build_zones(candidates, price, inst.zone_tolerance_pct)
    zones += manual_zones(cfg, inst.symbol, price)
    zones.sort(key=lambda z: z.mid, reverse=True)

    atr_now = vol.latest_atr(daily)
    report = ZoneReport(
        symbol=inst.symbol,
        name=inst.name,
        kind=inst.kind,
        date=today,
        price=price,
        change_1d_pct=vol.pct_change_over(daily, 1),
        change_7d_pct=vol.pct_change_over(daily, 7 if inst.is_crypto else 5),
        atr=atr_now[0] if atr_now else None,
        atr_pct=atr_now[1] if atr_now else None,
        elliott=elliott,
        levels=levels,
        zones=zones,
        position_units=cfg.positions.get(inst.symbol),
    )
    for tf in ("daily", "weekly"):
        primary = elliott[tf].primary
        if primary:
            report.reading = f"{TF_LABEL[tf]}chart: {primary.summary}"
            break
    else:
        report.reading = "Keine regelkonforme Zählung – nur Niveaus und Zonen"

    if inst.is_crypto:
        _finish_crypto(cfg, inst, report, daily, fx, btc, today)
    else:
        report.currency = "USD" if inst.region == "us" else ("" if inst.kind == "fx" else "EUR")
        report.trade_plan = build_trade_plan(daily, elliott["daily"].pivots)
        report.buy_zones = [
            z.model_copy(update={"role": "support", "label": f"Unterstützung {i}"})
            for i, z in enumerate(
                sorted((z for z in zones if z.side == "below"), key=lambda z: -z.mid)[:3], 1
            )
        ]
        report.target_zones = [
            z.model_copy(update={"role": "resistance", "label": f"Widerstand {i}"})
            for i, z in enumerate(
                sorted((z for z in zones if z.side == "above"), key=lambda z: z.mid)[:3], 1
            )
        ]
    prev_zones = None
    if previous:
        prev_zones = previous.get("buy_zones", []) + previous.get("target_zones", [])
    mark_changes(report.buy_zones + report.target_zones, prev_zones, inst.zone_tolerance_pct)
    return report


def _finish_crypto(cfg, inst, report: ZoneReport, daily, fx, btc, today: str) -> None:
    price = report.price
    # Prices are loaded in EUR; the other currency comes from EURUSD.
    rate = float(fx["close"].iloc[-1]) if fx is not None and not fx.empty else None
    report.fx_rate = rate
    if cfg.base_currency == "USD" and rate:  # the series was converted to USD beforehand
        report.currency, report.other_currency, to_other = "USD", "EUR", 1 / rate
    else:
        report.currency, report.other_currency, to_other = "EUR", "USD", rate
    report.price_other = price * to_other if to_other else None

    report.buy_zones = pick_buy_zones(report.zones, inst.zone_tolerance_pct)
    report.target_zones = pick_target_zones(report.zones)
    for zone in report.buy_zones + report.target_zones:
        zone.mid_other = zone.mid * to_other if to_other else None
        if report.position_units:
            zone.position_value = report.position_units * zone.mid
    below = [z for z in report.buy_zones if z.side == "below"]
    if any(z.side == "at" for z in report.buy_zones):
        report.nearest_buy_distance_pct = 0.0
    elif below:
        report.nearest_buy_distance_pct = max(z.distance_pct for z in below)

    if report.buy_zones:
        extreme = report.buy_zones[-1]
        report.invalidation = extreme.low
        report.invalidation_note = (
            f"Tagesschluss unter der {extreme.label} ({num(extreme.low)}): "
            "das Kaufzonen-Szenario ist falsch"
        )
    confirmation = _confirmation(daily, inst.zigzag_daily_pct, price)
    if confirmation:
        report.confirmation, note = confirmation
        report.confirmation_note = f"{note} = Wende wahrscheinlich"
    for tf in ("daily", "weekly"):
        primary = report.elliott[tf].primary
        if primary:
            window, note = _time_window(primary.time_windows, today)
            if window:
                report.time_window, report.time_window_note = window, f"{TF_LABEL[tf]}chart: {note}"
                break
    report.entry_hint = ENTRY_HINT
    if btc is not None and inst.symbol != cfg.btc_symbol:
        report.corr_btc_30 = vol.correlation(daily, btc, 30)
        report.corr_btc_90 = vol.correlation(daily, btc, 90)


def format_report(report: ZoneReport) -> str:
    """Plain-text rendering for ``radar zones <SYMBOL>``."""

    money = num

    cur = report.currency
    lines = [
        f"{report.name} ({report.symbol}) – Stand {report.date}",
        f"Kurs: {money(report.price)} {cur}"
        + (f" / {money(report.price_other)} {report.other_currency}" if report.price_other else ""),
    ]
    if report.change_1d_pct is not None:
        lines.append(
            f"Veränderung: 1 Tag {pct(report.change_1d_pct)}, "
            f"7 Tage {pct(report.change_7d_pct)}; ATR(14) {pct(report.atr_pct, sign=False)}"
        )
    lines.append(f"Lesart: {report.reading}")
    for tf, result in report.elliott.items():
        lines.append(f"\n[{TF_LABEL[tf]}chart, ZigZag {result.zigzag_pct:g} %]")
        if not result.counts:
            lines.append("  keine regelkonforme Zählung")
        for i, count in enumerate(result.counts):
            tag = "Hauptszenario" if i == 0 else f"Alternative {i}"
            lines.append(
                f"  {tag}: {count.summary} (Score {count.score}, Qualität {count.quality}"
                f"{', log' if count.log_scale else ''})"
            )
            lines.append(
                f"    Invalidierung: {money(count.invalidation)} – {count.invalidation_note}"
            )
            for level in count.targets:
                mark = " (erreicht)" if level.reached else ""
                lines.append(f"    Ziel {level.name}: {money(level.price)}{mark}")

    def zone_lines(title: str, zones: list[Zone]) -> None:
        if not zones:
            return
        lines.append(f"\n{title}:")
        for z in zones:
            other = f" / {money(z.mid_other)} {report.other_currency}" if z.mid_other else ""
            value = f", Positionswert {money(z.position_value)} {cur}" if z.position_value else ""
            change = f" [{z.change}]" if z.change else ""
            lines.append(
                f"  {z.label}: {money(z.low)}–{money(z.high)} {cur}{other} | "
                f"Score {z.score:g} ({z.strength}) | Abstand {pct(z.distance_pct)}{value}{change}"
            )
            lines.append(f"    {z.description}")

    crypto = report.kind == "crypto"
    zone_lines("Kaufzonen (unter dem Kurs)" if crypto else "Unterstützungszonen", report.buy_zones)
    zone_lines("Zielzonen (über dem Kurs)" if crypto else "Widerstandszonen", report.target_zones)
    if report.invalidation:
        lines.append(f"\nInvalidierung: {report.invalidation_note}")
    if report.confirmation:
        lines.append(f"Bestätigung: {report.confirmation_note} ({money(report.confirmation)})")
    if report.time_window:
        lines.append(
            f"Zeitfenster: {report.time_window[0]} bis {report.time_window[1]} "
            f"({report.time_window_note})"
        )
    if report.corr_btc_30 is not None:
        lines.append(
            f"Korrelation zu BTC: 30 Tage {num(report.corr_btc_30, 2)}, "
            f"90 Tage {num(report.corr_btc_90, 2)}"
        )
    plan = report.trade_plan
    if plan:
        lines += [
            f"\nTendenz: {plan.bias.upper()} – {plan.reason}",
            f"  Kontext: {plan.context}",
            f"  {plan.zone_name}: {money(plan.zone_low)}–{money(plan.zone_high)}",
            f"  Long: {plan.long_trigger} (Stop {money(plan.stop_long)})",
            f"  Short: {plan.short_trigger} (Stop {money(plan.stop_short)})",
        ]
    if report.entry_hint:
        lines.append(f"\n{report.entry_hint}")
    lines.append("\nSzenarien, keine Prognose. Keine Anlageberatung.")
    return "\n".join(lines)
