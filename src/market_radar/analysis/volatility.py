"""Volatility helpers: VIX rule of thumb, ATR, returns, correlation."""

from __future__ import annotations

import math

import pandas as pd


def expected_daily_move_pct(vix: float) -> float:
    """Rule of thumb: VIX / 16 = expected 1-sigma daily move of the S&P 500 in percent.

    16 is roughly the square root of 252 trading days.
    """
    return vix / 16.0


def expected_move_pct(vix: float, days: int) -> float:
    return vix / math.sqrt(252) * math.sqrt(days)


def atr(frame: pd.DataFrame, period: int = 14) -> pd.Series:
    """Average True Range with Wilder smoothing."""
    prev_close = frame["close"].shift(1)
    true_range = pd.concat(
        [
            frame["high"] - frame["low"],
            (frame["high"] - prev_close).abs(),
            (frame["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return true_range.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()


def latest_atr(frame: pd.DataFrame, period: int = 14) -> tuple[float, float] | None:
    """Return ``(atr, atr in percent of the last close)`` or None with too little data."""
    if len(frame) <= period:
        return None
    value = float(atr(frame, period).iloc[-1])
    return value, value / float(frame["close"].iloc[-1]) * 100


def pct_change_over(frame: pd.DataFrame, bars: int) -> float | None:
    if len(frame) <= bars:
        return None
    return float(frame["close"].iloc[-1] / frame["close"].iloc[-1 - bars] - 1) * 100


def correlation(a: pd.DataFrame, b: pd.DataFrame, days: int) -> float | None:
    """Correlation of daily returns over the last ``days`` common bars."""
    joined = pd.concat([a["close"], b["close"]], axis=1, join="inner").pct_change().dropna()
    if len(joined) < max(10, days // 2):
        return None
    tail = joined.tail(days)
    value = tail.iloc[:, 0].corr(tail.iloc[:, 1])
    return None if pd.isna(value) else float(value)
