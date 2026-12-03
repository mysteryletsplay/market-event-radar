"""Builds the JSON context Claude receives for scenarios and outcome classification."""

from __future__ import annotations

from typing import Any

from ..analysis import volatility as vol
from ..analysis.backtest import run_backtest
from ..config import Config
from ..data.calendar import Event
from ..data.store import Store


def market_snapshot(cfg: Config, store: Store) -> dict[str, Any]:
    """VIX with the expected daily move, plus last price, changes and ATR per instrument."""
    out: dict[str, Any] = {"vix": None, "instrumente": []}
    vix = store.load_prices(cfg.vix_symbol, "1d")
    if not vix.empty:
        value = float(vix["close"].iloc[-1])
        out["vix"] = {
            "stand": round(value, 2),
            "veraenderung_1t_prozent": _round(vol.pct_change_over(vix, 1)),
            "erwartete_tagesbewegung_prozent": round(vol.expected_daily_move_pct(value), 2),
            "hinweis": "Faustregel VIX/16, bezogen auf den S&P 500",
        }
    for inst in cfg.instruments:
        if inst.symbol == cfg.vix_symbol:
            continue
        daily = store.load_prices(inst.symbol, "1d")
        if daily.empty:
            continue
        atr = vol.latest_atr(daily)
        out["instrumente"].append(
            {
                "symbol": inst.symbol,
                "name": inst.name,
                "art": inst.kind,
                "kurs": round(float(daily["close"].iloc[-1]), 6),
                "stand": daily.index[-1].date().isoformat(),
                "veraenderung_1t_prozent": _round(vol.pct_change_over(daily, 1)),
                "veraenderung_5t_prozent": _round(vol.pct_change_over(daily, 5)),
                "atr14_prozent": _round(atr[1]) if atr else None,
            }
        )
    return out


def _round(value: float | None, digits: int = 2) -> float | None:
    return None if value is None else round(value, digits)


def event_payload(cfg: Config, event: Event) -> dict[str, Any]:
    return {
        "id": event.id,
        "typ": event.label_de,
        "titel": event.title,
        "waehrung": event.currency,
        "zeit_lokal": event.local_time(cfg.timezone).strftime("%Y-%m-%d %H:%M"),
        "zeitzone": cfg.timezone,
        "konsens": event.forecast,
        "vorwert": event.previous,
        "ist_wert": event.actual,
        "einzelwerte": [d.model_dump(exclude_none=True) for d in event.details],
        "notizen": event.notes or None,
    }


def history_payload(cfg: Config, store: Store, event: Event) -> dict[str, Any] | None:
    kind = event.backtest_kind
    if not kind:
        return None
    result = run_backtest(cfg, store, kind)
    return {
        "termintyp": result.label,
        "anzahl_termine": result.n_events,
        "zeitraum_jahre": result.lookback_years,
        "reaktionen": [
            {
                "symbol": row.symbol,
                "folgetag": row.next_day,
                "tagesspanne_median_prozent": _round(row.median_range_pct),
                "tagesspanne_max_prozent": _round(row.max_range_pct),
                "schlussveraenderung_median_abs_prozent": _round(row.median_abs_change_pct),
                "schlussveraenderung_max_abs_prozent": _round(row.max_abs_change_pct),
                "anteil_positive_tage_prozent": _round(row.up_share_pct, 0),
                "normale_tagesspanne_median_prozent": _round(row.normal_median_range_pct),
            }
            for row in result.rows
            if row.n
        ],
    }


def scenario_context(cfg: Config, store: Store, event: Event) -> dict[str, Any]:
    return {
        "termin": event_payload(cfg, event),
        "marktlage": market_snapshot(cfg, store),
        "historische_reaktion": history_payload(cfg, store, event),
        "instrumentenliste": [i.symbol for i in cfg.instruments],
    }


def outcome_context(
    cfg: Config, event: Event, scenarios: dict | None, reactions: list[dict]
) -> dict[str, Any]:
    return {
        "termin": event_payload(cfg, event),
        "szenarien_vorab": (scenarios or {}).get("antwort", {}).get("szenarien"),
        "kursreaktion": reactions,
    }
