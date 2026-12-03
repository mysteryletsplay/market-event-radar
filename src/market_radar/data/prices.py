"""Price data from Yahoo Finance (yfinance, with a direct chart-JSON fallback).

All frames use a UTC ``DatetimeIndex`` and the columns
``open, high, low, close, volume``.
"""

from __future__ import annotations

import logging
import time
from typing import Any

import pandas as pd

from ..config import Config, Instrument
from ..http import HttpError, request_json

log = logging.getLogger(__name__)

COLUMNS = ["open", "high", "low", "close", "volume"]
CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"


class PriceError(RuntimeError):
    pass


def empty_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=COLUMNS, index=pd.DatetimeIndex([], tz="UTC", name="ts"))


def parse_chart_json(payload: dict[str, Any]) -> pd.DataFrame:
    """Convert a Yahoo ``v8/finance/chart`` response into an OHLCV frame."""
    chart = payload.get("chart") or {}
    if chart.get("error"):
        raise PriceError(f"Yahoo error: {chart['error'].get('description', chart['error'])}")
    results = chart.get("result") or []
    if not results:
        raise PriceError("Yahoo returned no result")
    result = results[0]
    timestamps = result.get("timestamp") or []
    quotes = (result.get("indicators", {}).get("quote") or [{}])[0]
    if not timestamps or not quotes:
        return empty_frame()
    frame = pd.DataFrame(
        {col: quotes.get(col, [None] * len(timestamps)) for col in COLUMNS},
        index=pd.to_datetime(timestamps, unit="s", utc=True),
    )
    frame.index.name = "ts"
    return _clean(frame)


def _clean(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame[COLUMNS].apply(pd.to_numeric, errors="coerce")
    frame = frame.dropna(subset=["open", "high", "low", "close"])
    frame = frame[(frame[["open", "high", "low", "close"]] > 0).all(axis=1)]
    frame["volume"] = frame["volume"].fillna(0.0)
    frame = frame[~frame.index.duplicated(keep="last")].sort_index()
    return frame.astype(float)


def _normalize_daily_index(frame: pd.DataFrame) -> pd.DataFrame:
    """Daily bars: keep only the calendar date (exchange-local), stored as UTC midnight."""
    if frame.empty:
        return frame
    frame = frame.copy()
    frame.index = pd.DatetimeIndex(frame.index.date, tz="UTC", name="ts")
    return frame[~frame.index.duplicated(keep="last")]


def fetch_chart_json(symbol: str, range_: str, interval: str) -> pd.DataFrame:
    params: dict[str, Any] = {"interval": interval}
    if range_ == "max":
        # With range=max Yahoo silently downsamples to monthly bars; an explicit
        # period keeps the requested interval.
        params.update(period1=0, period2=int(time.time()) + 86400)
    else:
        params["range"] = range_
    payload = request_json(CHART_URL.format(symbol=symbol), params=params)
    result = (payload.get("chart", {}).get("result") or [{}])[0]
    frame = parse_chart_json(payload)
    if interval in ("1d", "1wk") and not frame.empty:
        # Shift to exchange-local time so the bar date is the trading date.
        offset = int((result.get("meta") or {}).get("gmtoffset") or 0)
        frame.index = frame.index + pd.Timedelta(seconds=offset)
        frame = _normalize_daily_index(frame)
    return frame


def fetch_yfinance(symbol: str, range_: str, interval: str) -> pd.DataFrame:
    import yfinance as yf  # imported lazily: slow import, optional at runtime

    raw = yf.Ticker(symbol).history(period=range_, interval=interval, auto_adjust=False)
    if raw is None or raw.empty:
        raise PriceError(f"yfinance returned no data for {symbol}")
    frame = raw.rename(columns=str.lower)[COLUMNS]
    if interval in ("1d", "1wk"):
        frame.index = pd.DatetimeIndex(frame.index.date, tz="UTC", name="ts")
    else:
        frame.index = frame.index.tz_convert("UTC")
        frame.index.name = "ts"
    return _clean(frame)


def fetch_history(
    symbol: str, range_: str = "10y", interval: str = "1d", prefer: str = "yfinance"
) -> pd.DataFrame:
    """Load OHLCV history, trying yfinance first and the chart endpoint as fallback."""
    sources = [fetch_yfinance, fetch_chart_json]
    if prefer != "yfinance":
        sources.reverse()
    errors: list[str] = []
    for source in sources:
        try:
            frame = source(symbol, range_, interval)
            if not frame.empty:
                return frame
            errors.append(f"{source.__name__}: empty")
        except (PriceError, HttpError) as exc:
            errors.append(f"{source.__name__}: {exc}")
        except Exception as exc:  # yfinance raises many different exception types
            errors.append(f"{source.__name__}: {type(exc).__name__}: {exc}")
    raise PriceError(f"no price data for {symbol} ({'; '.join(errors)})")


def divide_series(base: pd.DataFrame, divisor: pd.DataFrame) -> pd.DataFrame:
    """Divide OHLC of ``base`` by the close of ``divisor`` (e.g. USD price / EURUSD).

    The divisor is forward-filled over weekends/holidays, because crypto trades
    every day and FX does not.
    """
    if base.empty or divisor.empty:
        return empty_frame()
    rate = divisor["close"].reindex(base.index.union(divisor.index)).sort_index().ffill()
    rate = rate.reindex(base.index)
    out = base.copy()
    for col in ("open", "high", "low", "close"):
        out[col] = base[col] / rate
    return out.dropna(subset=["close"])


def to_weekly(daily: pd.DataFrame) -> pd.DataFrame:
    """Resample daily bars to weekly bars (weeks end on Sunday)."""
    if daily.empty:
        return empty_frame()
    weekly = daily.resample("W-SUN").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    )
    weekly = weekly.dropna(subset=["close"])
    weekly.index.name = "ts"
    return weekly


def load_instrument(
    cfg: Config, inst: Instrument, interval: str = "1d", range_: str | None = None, fetch=None
) -> pd.DataFrame:
    """Fetch an instrument, applying ``divide_by`` for synthetic pairs like SUI-EUR."""
    fetch = fetch or fetch_history
    range_ = range_ or inst.history or "10y"
    frame = fetch(inst.yahoo_symbol, range_, interval)
    if inst.divide_by:
        divisor = fetch(inst.divide_by, range_, interval)
        frame = divide_series(frame, divisor)
    return frame


def fetch_last_price(symbol: str) -> float:
    """Latest traded price from the chart endpoint (cheap: one small request)."""
    payload = request_json(
        CHART_URL.format(symbol=symbol), params={"range": "1d", "interval": "5m"}
    )
    results = (payload.get("chart") or {}).get("result") or []
    price = ((results[0] if results else {}).get("meta") or {}).get("regularMarketPrice")
    if not price or price <= 0:
        raise PriceError(f"no current price for {symbol}")
    return float(price)


def current_prices(cfg: Config, fetch=None) -> dict[str, float]:
    """Current price per configured instrument; failing symbols are left out."""
    fetch = fetch or fetch_last_price
    raw: dict[str, float] = {}
    out: dict[str, float] = {}
    for inst in cfg.instruments:
        try:
            for symbol in filter(None, (inst.yahoo_symbol, inst.divide_by)):
                if symbol not in raw:
                    raw[symbol] = fetch(symbol)
            price = raw[inst.yahoo_symbol]
            out[inst.symbol] = price / raw[inst.divide_by] if inst.divide_by else price
        except Exception as exc:
            log.warning("current price for %s failed: %s", inst.symbol, exc)
    return out
