import json
import re
from datetime import UTC, datetime

from market_radar import pipeline
from market_radar.dashboard.render import build_context, render_dashboard
from market_radar.data import calendar as cal

from .conftest import load_json
from .test_ai import make_answer

NOW = datetime(2026, 12, 3, 14, 0, tzinfo=UTC)


def fill(cfg, store, btc, gspc, gdaxi, vix, eurusd):
    for symbol, frame in (
        ("BTC-EUR", btc), ("^GSPC", gspc), ("^GDAXI", gdaxi), ("^VIX", vix), ("EURUSD=X", eurusd),
        ("ETH-EUR", btc * 0.03),
    ):  # fmt: skip
        store.save_prices(symbol, "1d", frame)
    pipeline.update_events(cfg, store, fetch=lambda url: load_json("ff_calendar_thisweek.json"))
    pipeline.compute_zones(cfg, store)


def test_dashboard_renders_all_sections(cfg, store, btc, gspc, gdaxi, vix, eurusd):
    fill(cfg, store, btc, gspc, gdaxi, vix, eurusd)
    payload = {
        "event_id": "nfp-2026-12-04", "day": "2026-12-03", "model": "claude-opus-5-5",
        "web_search_used": True, "created_at": "2026-12-03T14:00:00+01:00",
        "antwort": make_answer((50, 30, 20)).model_dump(),
    }  # fmt: skip
    store.save_scenarios("nfp-2026-12-04", "2026-12-03", "claude-opus-5-5", payload, 0.02)
    target = render_dashboard(cfg, store, NOW)
    html = target.read_text(encoding="utf-8")
    assert target == cfg.site_path / "index.html"
    for heading in (
        "Nächste Termine", "Szenarien", "Marktlage (VIX, erwartete Bewegung)",
        "Instrumente &amp; Zonen", "Krypto-Zonen",
        "Letzte Termine: was kam, wie reagierte der Markt",
    ):  # fmt: skip
        assert heading in html
    assert "Keine Anlageberatung" in html and "Not financial advice" in html
    assert "US-Arbeitsmarktbericht" in html and "14:30" in html and "Fed-Zinsentscheid" in html
    assert "Ausgang 1" in html and ">Markt<" in html  # scenario table with source badge
    assert "Extremzone" in html and "Kaufzonen unter dem Kurs" in html
    assert "Tendenz:" in html and "Historische Reaktion: US-Arbeitsmarktbericht" in html
    assert "Eurozone-Inflation" in html  # past event (1 Dec) with a daily reaction
    assert "forex_factory: ok" in html and "events.yaml: ok" in html
    assert "data-theme" in html and "prefers-color-scheme" in html  # light and dark theme
    data = json.loads(
        re.search(r'<script id="chart-data"[^>]*>(.*?)</script>', html, re.S).group(1)
    )
    btc_chart = data["charts"]["BTC-EUR"]
    assert btc_chart["log"] and len(btc_chart["views"]["daily"]["close"]) == 420
    assert len(btc_chart["views"]["weekly"]["close"]) > 500
    assert any(p["label"] for p in btc_chart["views"]["weekly"]["pivots"])  # wave labels
    assert {z["role"] for z in btc_chart["zones"]} == {"buy", "target"}
    assert data["vix"]["values"][-1] == 20.9


def test_dashboard_shows_source_failures_and_empty_state(cfg, store, vix):
    html = render_dashboard(cfg, store, NOW).read_text(encoding="utf-8")
    assert "Noch keine Zonen berechnet" in html and "Kalender: noch nicht geladen" in html
    store.set_meta(
        "calendar_status",
        [
            cal.SourceStatus(name="forex_factory", ok=False, error="HTTP 503").model_dump(
                mode="json"
            )
        ],
    )
    store.set_meta("price_status", {"errors": {"ETH-EUR": "no data"}})
    html = render_dashboard(cfg, store, NOW).read_text(encoding="utf-8")
    assert "forex_factory: AUSGEFALLEN – HTTP 503" in html
    assert "Kurse ETH-EUR: ausgefallen" in html


def test_overview_sorted_by_distance_to_buy_zone(cfg, store, btc, gspc, gdaxi, vix, eurusd):
    fill(cfg, store, btc, gspc, gdaxi, vix, eurusd)
    context = build_context(cfg, store, NOW)
    distances = [abs(r.nearest_buy_distance_pct) for r in context["overview"]]
    assert len(distances) == 2 and distances == sorted(distances)
    assert context["market"]["vix"]["move_day"] == 20.9 / 16


def test_html_is_escaped(cfg, store):
    events = cal.load_manual_events(cfg.events_path, cfg.timezone)
    events[0].notes = "<script>alert(1)</script>"
    store.upsert_events(events)
    html = render_dashboard(cfg, store, NOW).read_text(encoding="utf-8")
    assert "<script>alert(1)</script>" not in html and "&lt;script&gt;alert(1)" in html
