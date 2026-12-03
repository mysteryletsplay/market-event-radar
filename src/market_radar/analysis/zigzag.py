"""ZigZag pivots with a percentage threshold.

The threshold is ALWAYS applied to real prices. Applying a percentage to
log values would make the threshold meaningless (log values are tiny and
additive), so no pivots would be found. Log conversion happens later, in the
wave arithmetic.
"""

from __future__ import annotations

import pandas as pd
from pydantic import BaseModel


class Pivot(BaseModel):
    idx: int  # bar index in the source frame
    date: str  # ISO date/time of the bar
    price: float
    kind: str  # "H" or "L"
    confirmed: bool = True  # False for the last, still moving extreme


def zigzag(frame: pd.DataFrame, pct: float, use_high_low: bool = True) -> list[Pivot]:
    """Return alternating swing highs/lows that reversed by at least ``pct`` percent.

    ``use_high_low=True`` measures swings on bar highs and lows, otherwise on closes.
    The last pivot is the running extreme of the current leg (``confirmed=False``).
    """
    if frame.empty or pct <= 0:
        return []
    highs = (frame["high"] if use_high_low else frame["close"]).to_numpy(dtype=float)
    lows = (frame["low"] if use_high_low else frame["close"]).to_numpy(dtype=float)
    if (lows <= 0).any():
        raise ValueError("zigzag needs real, positive prices (not log values)")
    threshold = pct / 100.0
    dates = frame.index
    intraday = len(dates) > 1 and (dates[1] - dates[0]) < pd.Timedelta(days=1)

    def make(i: int, kind: str, confirmed: bool = True) -> Pivot:
        stamp = dates[i].isoformat() if intraday else dates[i].date().isoformat()
        price = highs[i] if kind == "H" else lows[i]
        return Pivot(idx=i, date=stamp, price=float(price), kind=kind, confirmed=confirmed)

    pivots: list[Pivot] = []
    trend = 0  # 0 = unknown, 1 = up, -1 = down
    hi = lo = 0
    for i in range(len(highs)):
        if highs[i] > highs[hi]:
            hi = i
        if lows[i] < lows[lo]:
            lo = i
        if trend <= 0 and lo < i and highs[i] >= lows[lo] * (1 + threshold):
            pivots.append(make(lo, "L"))
            trend, hi = 1, i
        elif trend >= 0 and hi < i and lows[i] <= highs[hi] * (1 - threshold):
            pivots.append(make(hi, "H"))
            trend, lo = -1, i
    if trend > 0:
        pivots.append(make(hi, "H", confirmed=False))
    elif trend < 0:
        pivots.append(make(lo, "L", confirmed=False))
    return pivots
