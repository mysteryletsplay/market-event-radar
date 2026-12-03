"""German number formatting for user-facing text."""

from __future__ import annotations


def num(value: float | None, digits: int | None = None) -> str:
    """Format like 48.064,31; the precision adapts to the size when not given."""
    if value is None:
        return "–"
    if digits is None:
        size = abs(value)
        digits = 0 if size >= 10000 else 2 if size >= 100 else 3 if size >= 1 else 5
    text = f"{value:,.{digits}f}"
    return text.replace(",", " ").replace(".", ",").replace(" ", ".")


def pct(value: float | None, digits: int = 1, sign: bool = True) -> str:
    if value is None:
        return "–"
    text = f"{value:+.{digits}f}" if sign else f"{value:.{digits}f}"
    return text.replace(".", ",") + " %"
