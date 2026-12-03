"""Elliott wave counts and Fibonacci levels on ZigZag pivots.

Counts are SCENARIOS with an invalidation level, never forecasts.

A window of the last ``k`` pivots is read either as an impulse (1-2-3-4-5) or
as an A-B-C correction. The leg into the last pivot is the wave that is
currently running. Only counts that satisfy the hard rules are returned:

* wave 2 never goes beyond the start of wave 1
* wave 3 is never the shortest of waves 1, 3 and 5
* wave 4 does not overlap wave 1

Wave arithmetic is done on log prices as soon as one leg moved more than 30 %.
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta

from pydantic import BaseModel, Field

from .zigzag import Pivot

FIB_RETRACEMENTS = (0.382, 0.5, 0.618, 0.786, 0.886)
C_TARGETS = (0.618, 0.786, 1.0, 1.272, 1.618)
TIME_RATIOS = (0.618, 1.0, 1.618)
LOG_MOVE_THRESHOLD = 0.30
WEAK_B_RETRACEMENT = 0.25


class Level(BaseModel):
    name: str
    price: float
    kind: str  # "target" | "retracement"
    reached: bool = False


class TimeWindow(BaseModel):
    ratio: float
    date: str
    reference: str  # which wave duration was used


class WaveCount(BaseModel):
    pattern: str  # "impulse" | "abc"
    direction: str  # "up" | "down": direction of wave 1 resp. wave A
    labels: list[str]
    points: list[Pivot]
    running_wave: str
    summary: str  # German one-liner, e.g. "Welle C läuft, C = 0,74 × A"
    score: int  # 0..100
    quality: str  # "gut" | "mittel" | "schwach"
    notes: list[str] = Field(default_factory=list)
    log_scale: bool = False
    targets: list[Level] = Field(default_factory=list)
    retracements: list[Level] = Field(default_factory=list)
    invalidation: float
    invalidation_note: str = ""
    time_windows: list[TimeWindow] = Field(default_factory=list)


class ElliottResult(BaseModel):
    timeframe: str
    zigzag_pct: float
    pivots: list[Pivot]
    counts: list[WaveCount]  # primary first, then alternatives

    @property
    def primary(self) -> WaveCount | None:
        return self.counts[0] if self.counts else None


def _de(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def needs_log(prices: list[float]) -> bool:
    """True when any leg between consecutive points moved more than 30 %."""
    return any(
        abs(b / a - 1) > LOG_MOVE_THRESHOLD for a, b in zip(prices, prices[1:], strict=False)
    )


def impulse_rules_ok(q: list[float]) -> bool:
    """Hard rules on oriented values (wave 1 points up). ``len(q)`` is 4..7."""
    n = len(q)
    if not (q[1] > q[0] and q[0] < q[2] < q[1]):  # wave 2 stays above the start of wave 1
        return False
    if not q[3] > q[2]:
        return False
    if n >= 5 and not (q[3] > q[1] and q[1] < q[4] < q[3]):  # wave 4 does not overlap wave 1
        return False
    if n >= 6:
        if not q[5] > q[4]:
            return False
        w1, w3, w5 = q[1] - q[0], q[3] - q[2], q[5] - q[4]
        if w3 < w1 and w3 < w5:  # wave 3 is never the shortest
            return False
    return not (n >= 7 and not (q[0] < q[6] < q[5]))


EXPANDED_FLAT_MAX_B = 1.4


def abc_rules_ok(q: list[float]) -> bool:
    """Correction on oriented values (wave A points up). ``len(q)`` is 3..5.

    Normally B stays within wave A (zigzag). Once wave C is visible, B may also
    exceed the start of A by up to 40 % of A (expanded flat).
    """
    n = len(q)
    if not (q[1] > q[0] and q[2] < q[1]):
        return False
    b_ret = (q[1] - q[2]) / (q[1] - q[0])
    if b_ret >= 1.0 and (n < 4 or b_ret > EXPANDED_FLAT_MAX_B):
        return False
    if n >= 4 and not q[3] > q[2]:
        return False
    # After a completed A-B-C the counter-move is only tracked while it stays inside it.
    return not (n >= 5 and not q[0] < q[4] < q[3])


def _quality(score: int, weak: bool) -> str:
    if weak or score < 45:
        return "schwach"
    return "gut" if score >= 70 else "mittel"


def _parse(date: str) -> datetime:
    return datetime.fromisoformat(date)


def _time_windows(start: Pivot, ref_a: Pivot, ref_b: Pivot, reference: str) -> list[TimeWindow]:
    duration = _parse(ref_b.date) - _parse(ref_a.date)
    if duration <= timedelta(0):
        return []
    begin = _parse(start.date)
    return [
        TimeWindow(ratio=r, date=(begin + duration * r).date().isoformat(), reference=reference)
        for r in TIME_RATIOS
    ]


class _Frame:
    """Oriented value space: wave 1 / wave A always points up."""

    def __init__(self, points: list[Pivot]):
        prices = [p.price for p in points]
        self.log = needs_log(prices)
        self.sign = 1 if prices[1] > prices[0] else -1
        values = [math.log(p) for p in prices] if self.log else prices
        self.q = [self.sign * v for v in values]

    def price(self, q: float) -> float:
        value = self.sign * q
        return math.exp(value) if self.log else value

    def levels(self, base: float, span: float, ratios, name: str, kind: str, forward: bool):
        """Fibonacci levels ``base ± ratio * span``; ``reached`` relative to the last point."""
        last = self.q[-1]
        out = []
        for r in ratios:
            q = base + r * span if forward else base - r * span
            reached = last >= q if forward else last <= q
            out.append(
                Level(
                    name=name.format(r=_de(r, 3)), price=self.price(q), kind=kind, reached=reached
                )
            )
        return out


def _impulse(points: list[Pivot]) -> WaveCount | None:
    f = _Frame(points)
    q, k = f.q, len(points)
    if not impulse_rules_ok(q):
        return None
    w1 = q[1] - q[0]
    earned = possible = 0
    notes: list[str] = []

    w2_ret = (q[1] - q[2]) / w1
    possible += 1
    earned += 0.382 <= w2_ret <= 0.786
    notes.append(f"Welle 2 = {_de(w2_ret * 100, 0)} % Rücklauf von Welle 1")
    if k >= 5:
        ratio = (q[3] - q[2]) / w1
        possible += 1
        earned += 1.4 <= ratio <= 2.7
        notes.append(f"Welle 3 = {_de(ratio)} × Welle 1")
    if k >= 6:
        w4_ret = (q[3] - q[4]) / (q[3] - q[2])
        possible += 1
        earned += 0.236 <= w4_ret <= 0.5
        notes.append(f"Welle 4 = {_de(w4_ret * 100, 0)} % Rücklauf von Welle 3")
    if k >= 7:
        w5 = q[5] - q[4]
        possible += 1
        earned += abs(w5 / w1 - 1) < 0.15 or abs(w5 / (q[3] - q[0]) - 0.618) < 0.1
        notes.append(f"Welle 5 = {_de(w5 / w1)} × Welle 1")

    targets: list[Level] = []
    retracements: list[Level] = []
    if k == 4:
        running, inv, inv_note = "3", q[2], "Bruch des Endes von Welle 2"
        ratio = (q[3] - q[2]) / w1
        summary = f"Welle 3 läuft, bisher {_de(ratio)} × Welle 1"
        targets = f.levels(q[2], w1, (1.0, 1.618, 2.618), "Welle 3 = {r} × W1", "target", True)
        windows = _time_windows(points[2], points[0], points[1], "Dauer Welle 1")
    elif k == 5:
        running, inv, inv_note = "4", q[1], "Überlappung mit Welle 1"
        w3 = q[3] - q[2]
        summary = f"Welle 4 läuft, bisher {_de((q[3] - q[4]) / w3 * 100, 0)} % Rücklauf von Welle 3"
        retracements = f.levels(
            q[3], w3, (0.236, 0.382, 0.5), "Welle 4 = {r} von W3", "retracement", False
        )
        targets = [
            Level(
                name="Welle 5 = W1 (ab aktuellem Extrem)", price=f.price(q[4] + w1), kind="target"
            ),
            Level(
                name="Welle 5 = 0,618 × (W1+W3) (ab aktuellem Extrem)",
                price=f.price(q[4] + 0.618 * (q[3] - q[0])),
                kind="target",
            ),
        ]
        windows = _time_windows(points[3], points[1], points[2], "Dauer Welle 2")
    elif k == 6:
        running, inv, inv_note = "5", q[4], "Bruch des Endes von Welle 4"
        summary = f"Welle 5 läuft, bisher {_de((q[5] - q[4]) / w1)} × Welle 1"
        last = q[5]
        for name, level in (
            ("Welle 5 = W1", q[4] + w1),
            ("Welle 5 = 0,618 × (W1+W3)", q[4] + 0.618 * (q[3] - q[0])),
            ("Welle 5 = 1,618 × W1", q[4] + 1.618 * w1),
        ):
            targets.append(
                Level(name=name, price=f.price(level), kind="target", reached=last >= level)
            )
        windows = _time_windows(points[4], points[0], points[1], "Dauer Welle 1")
    else:  # k == 7
        running, inv = "Korrektur", q[5]
        inv_note = "über/unter dem Ende von Welle 5 läuft der Impuls weiter"
        whole = q[5] - q[0]
        summary = (
            f"Impuls 1-5 abgeschlossen, Korrektur läuft "
            f"({_de((q[5] - q[6]) / whole * 100, 0)} % Rücklauf)"
        )
        retracements = f.levels(
            q[5], whole, FIB_RETRACEMENTS, "Korrektur {r} des Impulses", "retracement", False
        )
        windows = _time_windows(points[5], points[4], points[5], "Dauer Welle 5")

    score = round(100 * (0.6 * earned / possible + 0.4 * (k - 3) / 4))
    return WaveCount(
        pattern="impulse",
        direction="up" if f.sign > 0 else "down",
        labels=["0", "1", "2", "3", "4", "5", "(A)"][:k],
        points=points,
        running_wave=running,
        summary=summary,
        score=score,
        quality=_quality(score, False),
        notes=notes,
        log_scale=f.log,
        targets=targets,
        retracements=retracements,
        invalidation=f.price(inv),
        invalidation_note=inv_note,
        time_windows=windows,
    )


def _abc(points: list[Pivot]) -> WaveCount | None:
    f = _Frame(points)
    q, k = f.q, len(points)
    if not abc_rules_ok(q):
        return None
    a = q[1] - q[0]
    b_ret = (q[1] - q[2]) / a
    weak = k >= 4 and b_ret < WEAK_B_RETRACEMENT
    expanded = b_ret >= 1.0
    notes = [f"Welle B = {_de(b_ret * 100, 0)} % Rücklauf von Welle A"]
    if expanded:
        notes.append("Expanded Flat: Welle B läuft über den Start von Welle A hinaus")
    if weak:
        notes.append("Qualität schwach: Welle B läuft weniger als 25 % von A zurück")
    earned = possible = 0
    if k >= 4:
        possible += 1
        earned += 0.382 <= b_ret <= 0.786 or expanded

    targets: list[Level] = []
    retracements: list[Level] = []
    if k == 3:
        running, inv, inv_note = "B", q[0], "Bruch des Starts von Welle A (bzw. Welle 1)"
        summary = (
            f"Welle B (bzw. 2) läuft, bisher {_de(b_ret * 100, 0)} % Rücklauf von Welle A (bzw. 1)"
        )
        retracements = f.levels(
            q[1], a, FIB_RETRACEMENTS, "Rücklauf {r} von Welle A", "retracement", False
        )
        targets = [
            Level(
                name=f"C = {_de(r, 3)} × A (ab aktuellem Extrem)",
                price=f.price(q[2] + r * a),
                kind="target",
            )
            for r in (0.618, 1.0, 1.618)
        ]
        targets.append(
            Level(
                name="Alternative Welle 3 = 2,618 × W1 (ab aktuellem Extrem)",
                price=f.price(q[2] + 2.618 * a),
                kind="target",
            )
        )
        windows = _time_windows(points[1], points[0], points[1], "Dauer Welle A")
    elif k == 4:
        running, inv, inv_note = "C", q[2], "Bruch des Endes von Welle B"
        c_ratio = (q[3] - q[2]) / a
        possible += 1
        earned += 0.5 <= c_ratio <= 1.75
        summary = f"Welle C läuft, C = {_de(c_ratio)} × A" + (
            " (Expanded Flat)" if expanded else ""
        )
        targets = f.levels(q[2], a, C_TARGETS, "C = {r} × A", "target", True)
        whole = q[3] - q[0]
        retracements = f.levels(
            q[3], whole, (0.382, 0.5, 0.618), "Erholung {r} der Korrektur", "retracement", False
        )
        for level in retracements:
            level.reached = False
        windows = _time_windows(points[2], points[0], points[1], "Dauer Welle A")
    else:  # k == 5
        running, inv, inv_note = "Folgebewegung", q[3], "Bruch des Endes von Welle C"
        c_ratio = (q[3] - q[2]) / a
        possible += 1
        earned += any(abs(c_ratio - r) < 0.1 for r in C_TARGETS)
        whole = q[3] - q[0]
        summary = (
            f"A-B-C abgeschlossen (C = {_de(c_ratio)} × A), Gegenbewegung läuft "
            f"({_de((q[3] - q[4]) / whole * 100, 0)} % Rücklauf)"
        )
        retracements = f.levels(
            q[3], whole, FIB_RETRACEMENTS, "Rücklauf {r} der Korrektur", "retracement", False
        )
        for level in retracements:  # reached = the counter-move already got there
            level.reached = q[4] <= f.sign * _to_q(level.price, f)
        windows = _time_windows(points[3], points[0], points[1], "Dauer Welle A")

    base = earned / possible if possible else 0.5
    score = round(100 * (0.6 * base + 0.4 * (k - 2) / 3) * (0.6 if weak else 1.0))
    return WaveCount(
        pattern="abc",
        direction="up" if f.sign > 0 else "down",
        labels=["0", "A", "B", "C", "(X)"][:k],
        points=points,
        running_wave=running,
        summary=summary,
        score=score,
        quality="mittel" if expanded and not weak and score >= 70 else _quality(score, weak),
        notes=notes,
        log_scale=f.log,
        targets=targets,
        retracements=retracements,
        invalidation=f.price(inv),
        invalidation_note=inv_note,
        time_windows=windows,
    )


def _to_q(price: float, f: _Frame) -> float:
    return math.log(price) if f.log else price


def count_waves(pivots: list[Pivot], max_counts: int = 3) -> list[WaveCount]:
    """Return up to ``max_counts`` rule-conforming counts ending at the last pivot.

    An impulse reading is preferred as the main scenario; if none satisfies
    the hard rules the structure is read as an A-B-C correction.
    """
    impulses = [
        c for k in (7, 6, 5, 4) if len(pivots) >= k and (c := _impulse(pivots[-k:])) is not None
    ]
    corrections = [
        c for k in (5, 4, 3) if len(pivots) >= k and (c := _abc(pivots[-k:])) is not None
    ]
    impulses.sort(key=lambda c: c.score, reverse=True)
    corrections.sort(key=lambda c: c.score, reverse=True)

    def confirmed(count: WaveCount) -> bool:
        # With only 0-1-2 and a running third leg, an impulse is geometrically the
        # same as A-B-C. It only becomes the main scenario once the third leg is
        # longer than the first one.
        if len(count.points) >= 5:
            return True
        f = _Frame(count.points)
        return (f.q[3] - f.q[2]) >= (f.q[1] - f.q[0])

    first, second = (
        (impulses, corrections) if impulses and confirmed(impulses[0]) else (corrections, impulses)
    )
    ordered = [group.pop(0) for group in (first, second) if group]
    rest = sorted(impulses + corrections, key=lambda c: c.score, reverse=True)
    return (ordered + rest)[:max_counts]


def analyze(pivots: list[Pivot], timeframe: str, zigzag_pct: float) -> ElliottResult:
    return ElliottResult(
        timeframe=timeframe, zigzag_pct=zigzag_pct, pivots=pivots, counts=count_waves(pivots)
    )
