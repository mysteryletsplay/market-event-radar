"""High-level steps that tie data, analysis and output together."""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

from .config import Config
from .data import calendar as cal
from .data import prices as px
from .data.store import Store

log = logging.getLogger(__name__)


def update_prices(cfg: Config, store: Store, fetch=None) -> dict[str, str]:
    """Refresh daily history for every instrument. Returns ``{symbol: error}``."""
    errors: dict[str, str] = {}
    for inst in cfg.instruments:
        try:
            frame = px.load_instrument(cfg, inst, "1d", fetch=fetch)
            if frame.empty:
                raise px.PriceError("empty history")
            store.save_prices(inst.symbol, "1d", frame)
            log.info("prices %s: %d daily bars up to %s", inst.symbol, len(frame), frame.index[-1])
        except Exception as exc:  # one broken symbol must not stop the others
            errors[inst.symbol] = str(exc)[:200]
            log.error("prices %s failed: %s", inst.symbol, errors[inst.symbol])
    store.set_meta(
        "price_status",
        {"checked_at": datetime.now(UTC).isoformat(timespec="seconds"), "errors": errors},
    )
    return errors


def update_events(cfg: Config, store: Store, fetch=None) -> list[cal.SourceStatus]:
    """Refresh the calendar from both sources and remember each source's status."""
    events, statuses = cal.collect_events(cfg, **({"fetch": fetch} if fetch else {}))
    store.upsert_events(events)
    store.set_meta("calendar_status", [s.model_dump(mode="json") for s in statuses])
    return statuses


def compute_zones(cfg: Config, store: Store, symbols: list[str] | None = None) -> dict:
    """Recompute the zone report of every tradable instrument from stored prices.

    The report is stored per bar date, so re-running on the same day overwrites
    it and the previous day's zones stay available for the change markers.
    """
    from .analysis.zones import ZoneReport, analyze_instrument

    fx = store.load_prices(cfg.fx_symbol, "1d")
    btc = store.load_prices(cfg.btc_symbol, "1d")
    reports: dict[str, ZoneReport] = {}
    for inst in cfg.tradables:
        if symbols and inst.symbol not in symbols:
            continue
        daily = store.load_prices(inst.symbol, "1d")
        if daily.empty:
            continue  # the price download failed; already reported in price_status
        try:
            day = daily.index[-1].date().isoformat()
            previous = store.get_zones_before(inst.symbol, day)
            report = analyze_instrument(cfg, inst, daily, fx=fx, btc=btc, previous=previous)
            store.save_zones(inst.symbol, report.date, report.model_dump(mode="json"))
            reports[inst.symbol] = report
        except Exception as exc:  # keep going with the other instruments
            log.error("zones %s failed: %s", inst.symbol, exc)
    return reports


def load_zone_reports(cfg: Config, store: Store) -> dict:
    """Latest stored zone report per instrument."""
    from .analysis.zones import ZoneReport

    out = {}
    for inst in cfg.tradables:
        payload = store.get_zones(inst.symbol)
        if payload:
            out[inst.symbol] = ZoneReport.model_validate(payload)
    return out


def generate_scenarios(
    cfg: Config, store: Store, service, *, now: datetime | None = None, days: int = 7
) -> dict:
    """Create AI scenarios for upcoming events (at most one generation per event and day)."""
    from .ai.context import scenario_context
    from .ai.scenarios import CostLimitReached, ScenarioError

    now = now or datetime.now(UTC)
    day = now.astimezone(ZoneInfo(cfg.timezone)).date().isoformat()
    status: dict = {"day": day, "generated": [], "cached": [], "errors": {}}
    if not cfg.ai.enabled:
        status["errors"]["ai"] = "disabled in config"
    else:
        for event in cal.upcoming(store.events_between(now, now + timedelta(days=days)), now, days):
            if event.kind in cal.PARENT_KIND or not event.backtest_kind:
                continue  # press conferences share the decision's scenarios
            if store.get_scenarios(event.id, day):
                status["cached"].append(event.id)
                continue
            try:
                service.scenarios_for(event, scenario_context(cfg, store, event), day=day)
                status["generated"].append(event.id)
            except CostLimitReached as exc:
                status["errors"]["cost_limit"] = str(exc)
                break
            except ScenarioError as exc:
                log.error("scenarios for %s failed: %s", event.id, exc)
                status["errors"][event.id] = str(exc)
    status["cost_today_usd"] = round(store.ai_cost(day), 4)
    store.set_meta("ai_status", status)
    return status


def update_data(cfg: Config, store: Store) -> dict:
    errors = update_prices(cfg, store)
    statuses = update_events(cfg, store)
    reports = compute_zones(cfg, store)
    return {"price_errors": errors, "calendar": statuses, "zones": len(reports)}
