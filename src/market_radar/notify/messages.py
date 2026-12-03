"""Telegram message texts (German, HTML parse mode)."""

from __future__ import annotations

from datetime import datetime
from html import escape
from typing import Any
from zoneinfo import ZoneInfo

from ..analysis import volatility as vol
from ..analysis.zones import ZoneReport
from ..config import Config
from ..data.calendar import Event
from ..data.store import Store
from ..fmt import num, pct

FOOTER = "\n<i>Szenarien zur Orientierung – keine Prognose, keine Anlageberatung.</i>"
TENDENZ = {"long": "▲ Long", "short": "▼ Short", "abwarten": "● Abwarten"}
ABWEICHUNG = {
    "ueber_erwartung": "über Erwartung",
    "unter_erwartung": "unter Erwartung",
    "im_rahmen": "im Rahmen der Erwartung",
    "unklar": "unklar",
}
HELP = (
    "<b>Market Event Radar</b>\n"
    "/heute – Termine von heute\n"
    "/woche – Termine der nächsten 7 Tage\n"
    "/vix – VIX und erwartete Bewegung\n"
    "/zonen – Übersicht; /zonen BTC für ein Instrument\n"
    "/status – Datenquellen und Dienststatus" + FOOTER
)


def e(value: Any) -> str:
    return escape(str(value if value is not None else "–"))


def vix_line(store: Store, cfg: Config) -> str:
    vix = store.load_prices(cfg.vix_symbol, "1d")
    if vix.empty:
        return "VIX: keine Daten"
    value = float(vix["close"].iloc[-1])
    return (
        f"VIX {num(value, 2)} ({pct(vol.pct_change_over(vix, 1))} zum Vortag) → erwartete "
        f"Tagesbewegung S&amp;P 500 ± {pct(vol.expected_daily_move_pct(value), 2, sign=False)} "
        f"(VIX/16)"
    )


def event_line(event: Event, cfg: Config, with_date: bool = False) -> str:
    local = event.local_time(cfg.timezone)
    when = local.strftime("%a %d.%m. %H:%M") if with_date else local.strftime("%H:%M")
    text = f"<b>{when}</b> {e(event.label_de)}"
    facts = []
    if event.forecast:
        facts.append(f"Erwartung {e(event.forecast)}")
    if event.previous:
        facts.append(f"Vorwert {e(event.previous)}")
    return text + (f" – {', '.join(facts)}" if facts else "")


def scenario_table(scenarios: dict | None) -> str:
    if not scenarios:
        return "Keine Szenarien vorhanden (KI nicht verfügbar)."
    lines = []
    for s in scenarios["antwort"]["szenarien"]:
        source = "Markt" if s["quelle"] == "markt" else "Schätzung"
        lines.append(
            f"• <b>{num(s['wahrscheinlichkeit_prozent'], 0)} %</b> ({source}) "
            f"{e(s['ergebnis_beschreibung'])}\n   → {e(s['erwartete_reaktion'])} "
            f"· {TENDENZ[s['tendenz']]}"
        )
    return "\n".join(lines)


def reminder(event: Event, cfg: Config, store: Store, scenarios: dict | None, minutes: int) -> str:
    lines = [
        f"⏰ <b>In {minutes} Minuten: {e(event.label_de)}</b>",
        event_line(event, cfg),
    ]
    for detail in event.details:
        if detail.name != event.title and (detail.forecast or detail.previous):
            lines.append(
                f"  {e(detail.name)}: Erwartung {e(detail.forecast)}, Vorwert {e(detail.previous)}"
            )
    if event.notes:
        lines.append(f"<i>{e(event.notes)}</i>")
    lines += ["", "<b>Szenarien</b>", scenario_table(scenarios), "", vix_line(store, cfg)]
    return "\n".join(lines) + FOOTER


def followup(event: Event, cfg: Config, outcome: dict, minutes: int) -> str:
    ai = outcome.get("ai") or {}
    actual = event.actual or outcome.get("actual") or ai.get("ist_wert") or "nicht erfasst"
    lines = [
        f"📊 <b>{e(event.label_de)} – {minutes} Minuten danach</b>",
        f"Ist: <b>{e(actual)}</b> · Erwartung: {e(event.forecast)} · Vorwert: {e(event.previous)}",
    ]
    if ai.get("abweichung"):
        lines.append(f"Ergebnis: {ABWEICHUNG.get(ai['abweichung'], ai['abweichung'])}")
    reactions = outcome.get("reactions") or []
    if reactions:
        lines += ["", f"<b>Reaktion</b> ({e(outcome.get('basis', 'vorher → nachher'))})"]
        for r in reactions:
            lines.append(
                f"{e(r['name'])}: {num(r['before'])} → {num(r['after'])} "
                f"(<b>{pct(r['change_pct'], 2)}</b>)"
            )
    else:
        lines.append("Keine Kursreaktion erfasst.")
    if ai.get("einordnung"):
        lines += ["", f"<b>Einordnung</b>: {e(ai['einordnung'])}"]
    return "\n".join(lines) + FOOTER


def near_zone_lines(reports: dict[str, ZoneReport], near_pct: float) -> list[str]:
    lines = []
    for report in reports.values():
        for zone in report.buy_zones + report.target_zones:
            if abs(zone.distance_pct) <= near_pct:
                where = "in der Zone" if zone.side == "at" else f"{pct(zone.distance_pct)} entfernt"
                lines.append(
                    f"• {e(report.name)}: {e(zone.label)} {num(zone.low)}–{num(zone.high)} "
                    f"({where}, Score {num(zone.score, 1)})"
                )
    return lines


def morning_brief(
    cfg: Config, store: Store, events: list[Event], reports: dict[str, ZoneReport], now: datetime
) -> str:
    local = now.astimezone(ZoneInfo(cfg.timezone))
    lines = [f"☀️ <b>Morgen-Brief {local:%d.%m.%Y}</b>", "", "<b>Termine heute</b>"]
    lines += [event_line(ev, cfg) for ev in events] or ["Keine wichtigen Termine."]
    lines += [
        "",
        vix_line(store, cfg),
        "",
        f"<b>Instrumente nahe an Zonen</b> (≤ {num(cfg.notify.near_zone_pct, 1)} %)",
    ]
    lines += near_zone_lines(reports, cfg.notify.near_zone_pct) or ["Keine."]
    return "\n".join(lines) + FOOTER


def events_list(cfg: Config, events: list[Event], title: str, with_date: bool) -> str:
    lines = [f"<b>{title}</b>"]
    lines += [event_line(ev, cfg, with_date) for ev in events] or ["Keine wichtigen Termine."]
    return "\n".join(lines) + FOOTER


def zones_overview(reports: dict[str, ZoneReport]) -> str:
    lines = ["<b>Zonen-Übersicht</b> (nächste Zone unter / über dem Kurs)"]
    for report in reports.values():
        below = report.buy_zones[0] if report.buy_zones else None
        above = report.target_zones[0] if report.target_zones else None
        parts = [f"<b>{e(report.name)}</b> {num(report.price)}"]
        if below:
            parts.append(f"↓ {num(below.low)}–{num(below.high)} ({pct(below.distance_pct)})")
        if above:
            parts.append(f"↑ {num(above.low)}–{num(above.high)} ({pct(above.distance_pct)})")
        lines.append(" · ".join(parts))
    if len(lines) == 1:
        lines.append("Noch keine Zonen berechnet.")
    lines.append("Details: /zonen BTC")
    return "\n".join(lines) + FOOTER


def zone_detail(report: ZoneReport) -> str:
    cur = report.currency
    lines = [
        f"<b>{e(report.name)}</b> {num(report.price)} {cur} "
        f"({pct(report.change_1d_pct)} / 7 T {pct(report.change_7d_pct)})",
        f"Lesart: {e(report.reading)}",
    ]
    crypto = report.kind == "crypto"
    for title, zones in (
        ("Zielzonen" if crypto else "Widerstand", report.target_zones),
        ("Kaufzonen" if crypto else "Unterstützung", report.buy_zones),
    ):
        if zones:
            lines.append(f"\n<b>{title}</b>")
        for z in zones:
            lines.append(
                f"{e(z.label)}: {num(z.low)}–{num(z.high)} · Score {num(z.score, 1)} "
                f"({e(z.strength)}) · {pct(z.distance_pct)}\n   <i>{e(z.description)}</i>"
            )
    if report.invalidation:
        lines.append(f"\nInvalidierung: {e(report.invalidation_note)}")
    if report.confirmation:
        lines.append(f"Bestätigung: {e(report.confirmation_note)} ({num(report.confirmation)})")
    if report.time_window:
        lines.append(f"Zeitfenster: {report.time_window[0]} bis {report.time_window[1]}")
    plan = report.trade_plan
    if plan:
        lines.append(
            f"\nTendenz: <b>{TENDENZ[plan.bias]}</b> – {e(plan.reason)}\n"
            f"{e(plan.zone_name)}: {num(plan.zone_low)}–{num(plan.zone_high)}\n"
            f"Long: {e(plan.long_trigger)}\nShort: {e(plan.short_trigger)}"
        )
    return "\n".join(lines) + FOOTER


def status(cfg: Config, store: Store, now: datetime, telegram_ok: bool, ai_ok: bool) -> str:
    lines = ["<b>Status</b>"]
    for item in store.get_meta("calendar_status", []) or []:
        state = (
            f"ok ({item['count']} Termine)" if item["ok"] else f"AUSGEFALLEN: {e(item['error'])}"
        )
        lines.append(f"Kalender {e(item['name'])}: {state}")
    price_status = store.get_meta("price_status", {}) or {}
    errors = price_status.get("errors") or {}
    lines.append(
        f"Kurse: {len(cfg.instruments) - len(errors)}/{len(cfg.instruments)} ok"
        + (f" (Fehler: {e(', '.join(errors))})" if errors else "")
        + (f", Stand {e(price_status.get('checked_at', '?'))[:16]} UTC" if price_status else "")
    )
    day = now.astimezone(ZoneInfo(cfg.timezone)).date().isoformat()
    ai_state = "aktiv" if ai_ok and cfg.ai.enabled else "nicht verfügbar"
    lines.append(
        f"KI: {ai_state}, Kosten heute {num(store.ai_cost(day), 2)} $ "
        f"von {num(cfg.ai.daily_cost_limit_usd, 2)} $"
    )
    lines.append(f"Telegram: {'ok' if telegram_ok else 'nicht konfiguriert'}")
    heartbeat = store.get_meta("heartbeat")
    lines.append(
        f"Dienst: {'läuft, letzter Takt ' + e(heartbeat)[:16] if heartbeat else 'kein Takt'}"
    )
    return "\n".join(lines)


def zone_alert(
    report: ZoneReport,
    kind: str,
    zone=None,
    price: float | None = None,
    level: float | None = None,
    note: str = "",
) -> str:
    head = f"<b>{e(report.name)}</b> bei {num(price or report.price)} {report.currency}"
    if kind == "reached" and zone is not None:
        return (
            f"🎯 {head}: {e(zone.label)} erreicht ({num(zone.low)}–{num(zone.high)}, "
            f"Score {num(zone.score, 1)}, {e(zone.strength)})\n<i>{e(zone.description)}</i>"
            + FOOTER
        )
    if kind == "confirmed" and zone is not None:
        return (
            f"✅ {head}: {e(zone.label)} bestätigt – Tagesschluss wieder über "
            f"{num(zone.high)} nach Test der Zone ({num(zone.low)}–{num(zone.high)})." + FOOTER
        )
    return f"⚠️ {head}: Invalidierungslevel {num(level)} gebrochen. {e(note)}" + FOOTER
