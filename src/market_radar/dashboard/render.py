"""Static HTML dashboard (Jinja2 template, Chart.js from a CDN, no build step)."""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
from jinja2 import Environment, PackageLoader, select_autoescape

from .. import DISCLAIMER_DE, __version__
from ..analysis import volatility as vol
from ..analysis.backtest import day_moves, run_backtest, use_next_day
from ..analysis.zones import TF_LABEL, ZoneReport
from ..config import Config
from ..data.calendar import PARENT_KIND, Event
from ..data.prices import to_weekly
from ..data.store import Store
from ..fmt import num, pct
from ..pipeline import load_zone_reports

log = logging.getLogger(__name__)

DAILY_BARS = 420
WEEKDAYS = ["Mo", "Di", "Mi", "Do", "Fr", "Sa", "So"]
TENDENZ_LABEL = {"long": "Long", "short": "Short", "abwarten": "Abwarten"}


def _env() -> Environment:
    env = Environment(
        loader=PackageLoader("market_radar.dashboard", "templates"),
        autoescape=select_autoescape(["html", "j2"]),
        trim_blocks=True,
        lstrip_blocks=True,
    )
    env.filters["num"] = num
    env.filters["pct"] = pct
    env.filters["sign"] = lambda v: (
        "" if v is None else ("up" if v > 0 else "down" if v < 0 else "")
    )
    return env


def _local(event: Event, tz: str) -> dict[str, str]:
    local = event.local_time(tz)
    return {
        "date": f"{WEEKDAYS[local.weekday()]}, {local:%d.%m.%Y}",
        "time": f"{local:%H:%M}",
        "iso": local.isoformat(),
    }


def _event_row(cfg: Config, store: Store, event: Event) -> dict[str, Any]:
    scenarios = store.get_scenarios(event.id)
    parent = PARENT_KIND.get(event.kind)
    if not scenarios and parent:
        scenarios = store.get_scenarios(event.id.replace(event.kind, parent, 1))
    return {
        "event": event,
        "when": _local(event, cfg.timezone),
        "label": event.label_de,
        "scenarios": scenarios if not parent else None,
        "has_scenarios": bool(scenarios),
    }


def _market(cfg: Config, store: Store) -> dict[str, Any]:
    out: dict[str, Any] = {"vix": None, "rows": [], "vix_series": None}
    vix = store.load_prices(cfg.vix_symbol, "1d")
    move = None
    if not vix.empty:
        value = float(vix["close"].iloc[-1])
        move = vol.expected_daily_move_pct(value)
        out["vix"] = {
            "value": value,
            "date": vix.index[-1].date().isoformat(),
            "change_1d": vol.pct_change_over(vix, 1),
            "move_day": move,
            "move_week": vol.expected_move_pct(value, 5),
            "level": "ruhig"
            if value < 15
            else "normal"
            if value < 20
            else "erhöht"
            if value < 30
            else "Stress",
        }
        tail = vix["close"].tail(120)
        out["vix_series"] = {
            "labels": [ts.date().isoformat() for ts in tail.index],
            "values": [round(float(v), 2) for v in tail],
        }
    for inst in cfg.instruments:
        if inst.symbol == cfg.vix_symbol:
            continue
        daily = store.load_prices(inst.symbol, "1d")
        if daily.empty:
            continue
        atr = vol.latest_atr(daily)
        price = float(daily["close"].iloc[-1])
        out["rows"].append(
            {
                "symbol": inst.symbol,
                "name": inst.name,
                "kind": inst.kind,
                "price": price,
                "date": daily.index[-1].date().isoformat(),
                "change_1d": vol.pct_change_over(daily, 1),
                "change_5d": vol.pct_change_over(daily, 5),
                "atr": atr[0] if atr else None,
                "atr_pct": atr[1] if atr else None,
                # The VIX rule of thumb describes the S&P 500; only shown for equity indices.
                "vix_move_abs": price * move / 100
                if move and inst.kind in ("index", "etf")
                else None,
            }
        )
    return out


def _past_event(cfg: Config, store: Store, event: Event) -> dict[str, Any]:
    """Actual vs. expectation and the market reaction of a past event."""
    outcome = store.get_outcome(event.id) or {}
    reactions = outcome.get("reactions") or []
    basis = "Kurs 60 Min. vorher → 90 Min. nachher" if reactions else "Tagesveränderung (Schluss)"
    if not reactions:
        kind = event.backtest_kind
        event_day = event.time.astimezone(ZoneInfo("America/New_York")).date()
        for inst in cfg.instruments:
            if inst.kind not in ("index", "fx") and inst.symbol != cfg.btc_symbol:
                continue
            daily = store.load_prices(inst.symbol, "1d")
            moves = day_moves(daily, [event_day], bool(kind) and use_next_day(kind, inst))
            if moves:
                reactions.append(
                    {"symbol": inst.symbol, "name": inst.name, "change_pct": moves[0].change_pct}
                )
    return {
        "event": event,
        "when": _local(event, cfg.timezone),
        "label": event.label_de,
        "actual": event.actual or outcome.get("actual"),
        "reactions": reactions,
        "basis": basis,
        "ai": outcome.get("ai"),
    }


def _series(frame: pd.DataFrame, intraday_digits: int) -> dict[str, list]:
    return {
        "labels": [ts.date().isoformat() for ts in frame.index],
        "close": [round(float(v), intraday_digits) for v in frame["close"]],
    }


def _digits(price: float) -> int:
    return 2 if price >= 100 else 4 if price >= 1 else 6


def _chart_payload(report: ZoneReport, daily: pd.DataFrame) -> dict[str, Any]:
    """Everything the browser needs to draw one instrument chart."""
    digits = _digits(report.price)
    frames = {"daily": daily.tail(DAILY_BARS), "weekly": to_weekly(daily)}
    views: dict[str, Any] = {}
    for tf, frame in frames.items():
        data = _series(frame, digits)
        result = report.elliott.get(tf)
        pivots = []
        if result:
            labels = {}
            if result.primary:
                labels = {
                    p.date: lab
                    for p, lab in zip(result.primary.points, result.primary.labels, strict=False)
                }
            first = data["labels"][0] if data["labels"] else ""
            for pivot in result.pivots:
                if pivot.date >= first and pivot.date in set(data["labels"]):
                    pivots.append(
                        {
                            "x": pivot.date,
                            "y": round(pivot.price, digits),
                            "label": labels.get(pivot.date, ""),
                        }
                    )
        views[tf] = {**data, "pivots": pivots}

    lows, highs = float(frames["daily"]["low"].min()), float(frames["daily"]["high"].max())
    important = ("ath", "cycle_high", "cycle_low", "year_high", "year_low", "sma200d", "sma200w")
    levels = [
        {"name": lv.name, "price": round(lv.price, digits)}
        for lv in report.levels
        if lv.kind in important and lows * 0.6 <= lv.price <= highs * 1.25
    ]
    fibs = []
    for tf in ("weekly", "daily"):
        primary = report.elliott[tf].primary if tf in report.elliott else None
        if primary:
            fibs += [
                {"name": f"{TF_LABEL[tf][0]}: {lv.name}", "price": round(lv.price, digits)}
                for lv in primary.targets
                if not lv.reached and lows * 0.5 <= lv.price <= highs * 1.3
            ][:4]
    zones = [
        {"low": z.low, "high": z.high, "role": z.role, "label": z.label}
        for z in report.buy_zones + report.target_zones
    ]
    if report.trade_plan:
        plan = report.trade_plan
        role = "resistance" if "Widerstand" in plan.zone_name else "support"
        zones.append(
            {"low": plan.zone_low, "high": plan.zone_high, "role": role, "label": "61,8–78,6 %"}
        )
    return {
        "name": report.name,
        "currency": report.currency,
        "log": report.kind == "crypto",
        "views": views,
        "zones": zones,
        "levels": levels[:10],
        "fibs": fibs,
        "invalidation": report.invalidation,
        "confirmation": report.confirmation,
    }


def build_context(cfg: Config, store: Store, now: datetime | None = None) -> dict[str, Any]:
    now = now or datetime.now(UTC)
    tz = ZoneInfo(cfg.timezone)
    upcoming = [
        _event_row(cfg, store, e) for e in store.events_between(now, now + timedelta(days=21))
    ]
    past = [
        _past_event(cfg, store, e)
        for e in reversed(store.events_between(now - timedelta(days=21), now))
    ]
    reports = load_zone_reports(cfg, store)
    charts: dict[str, Any] = {}
    for symbol, report in reports.items():
        daily = store.load_prices(symbol, "1d")
        if not daily.empty:
            try:
                charts[symbol] = _chart_payload(report, daily)
            except Exception as exc:  # a chart must never break the page
                log.error("chart payload for %s failed: %s", symbol, exc)
    cryptos = [r for r in reports.values() if r.kind == "crypto"]
    others = [r for r in reports.values() if r.kind != "crypto"]
    overview = sorted(
        cryptos,
        key=lambda r: (
            abs(r.nearest_buy_distance_pct) if r.nearest_buy_distance_pct is not None else 1e9
        ),
    )
    backtests = []
    seen: set[str] = set()
    for row in upcoming:
        kind = row["event"].backtest_kind
        if kind and kind not in seen:
            seen.add(kind)
            try:
                backtests.append(run_backtest(cfg, store, kind))
            except Exception as exc:
                log.error("backtest %s failed: %s", kind, exc)
    price_status = store.get_meta("price_status", {}) or {}
    return {
        "version": __version__,
        "generated": now.astimezone(tz).strftime("%d.%m.%Y %H:%M"),
        "timezone": cfg.timezone,
        "disclaimer": DISCLAIMER_DE,
        "upcoming": upcoming,
        "scenario_events": [r for r in upcoming if r["scenarios"]],
        "past": past,
        "market": _market(cfg, store),
        "backtests": backtests,
        "cryptos": cryptos,
        "others": others,
        "overview": overview,
        "charts": charts,
        "calendar_status": store.get_meta("calendar_status", []) or [],
        "price_errors": price_status.get("errors", {}),
        "ai_status": store.get_meta("ai_status", {}) or {},
        "ai_enabled": cfg.ai.enabled,
        "tendenz_label": TENDENZ_LABEL,
        "tf_label": TF_LABEL,
        "has_positions": bool(cfg.positions),
    }


def render_dashboard(cfg: Config, store: Store, now: datetime | None = None) -> Path:
    """Write ``site/index.html`` and return its path."""
    html = _env().get_template("index.html.j2").render(**build_context(cfg, store, now))
    cfg.site_path.mkdir(parents=True, exist_ok=True)
    target = cfg.site_path / "index.html"
    target.write_text(html, encoding="utf-8")
    return target
