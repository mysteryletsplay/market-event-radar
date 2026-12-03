"""Telegram bot and scheduler logic with a fake chat and injected prices (no network)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest
from typer.testing import CliRunner

from market_radar import pipeline
from market_radar.cli import app
from market_radar.data.calendar import Event
from market_radar.http import HttpError
from market_radar.notify import messages as msg
from market_radar.notify.scheduler import build_scheduler, poll_commands
from market_radar.notify.service import RadarService, _last_completed_bar, is_important
from market_radar.notify.telegram import TelegramClient, TelegramError, split_message

NOW = datetime(2026, 12, 4, 12, 30, tzinfo=UTC)  # 13:30 Berlin, one hour before NFP
NFP_TIME = datetime(2026, 12, 4, 13, 30, tzinfo=UTC)


class FakeTelegram:
    configured = True
    chat_id = "42"

    def __init__(self):
        self.sent: list[str] = []
        self.fail = False

    def send(self, text: str) -> None:
        if self.fail:
            raise TelegramError("boom")
        self.sent.append(text)


class FakeScenarios:
    def __init__(self, store):
        self.store, self.calls = store, 0

    def scenarios_for(self, event, context, day=None, force=False):
        self.calls += 1
        payload = {"antwort": {"szenarien": [SCENARIO], "zusammenfassung": "x"}}
        self.store.save_scenarios(event.id, day, "test-model", payload, 0.0)

    def classify_outcome(self, event, context, day=None):
        return {
            "ist_wert": "120K",
            "abweichung": "ueber_erwartung",
            "eingetretenes_szenario": "Stark",
            "einordnung": "Deutlich <über> Erwartung.",
        }


SCENARIO = {
    "ergebnis_beschreibung": "Stellen > 150K",
    "wahrscheinlichkeit_prozent": 100,
    "quelle": "schaetzung",
    "erwartete_reaktion": "USD fester",
    "tendenz": "short",
    "betroffene_instrumente": ["EURUSD=X"],
    "begruendung": "Test",
}


def nfp() -> Event:
    return Event(
        id="nfp-2026-12-04",
        title="Non-Farm Employment Change",
        kind="nfp",
        currency="USD",
        impact="High",
        time=NFP_TIME,
        forecast="92K",
        previous="119K",
        source="test",
    )


@pytest.fixture
def seeded(cfg, store, btc, gspc, vix, eurusd):
    store.save_prices("BTC-EUR", "1d", btc)
    store.save_prices("^GSPC", "1d", gspc)
    store.save_prices("^VIX", "1d", vix)
    store.save_prices("EURUSD=X", "1d", eurusd)
    store.upsert_events([nfp()])
    pipeline.compute_zones(cfg, store, ["BTC-EUR", "^GSPC"])
    return store


def make(cfg, store, prices=None, scenarios=None):
    telegram = FakeTelegram()
    table = prices if prices is not None else {}

    def fetch(symbol):
        return table[symbol]

    service = RadarService(
        cfg, store, telegram, scenarios, price_fetch=fetch, updater=lambda c, s: {"ok": True}
    )
    return service, telegram, table


# ---------------------------------------------------------------- telegram
def test_split_message_keeps_lines_and_limit():
    text = "\n".join(f"line {i} " + "x" * 50 for i in range(200))
    parts = split_message(text, 500)
    assert all(len(p) <= 500 for p in parts)
    assert "\n".join(parts) == text
    assert split_message("y" * 1200, 500) == ["y" * 500, "y" * 500, "y" * 200]


def test_client_sends_html_to_configured_chat_only():
    calls = []

    def request(url, **kwargs):
        calls.append((url, kwargs))
        return {"ok": True, "result": []}

    client = TelegramClient("123:secret", 42, request=request)
    client.send("<b>hi</b>")
    url, kwargs = calls[0]
    assert url.endswith("/sendMessage")
    assert kwargs["json_body"]["chat_id"] == "42"
    assert kwargs["json_body"]["parse_mode"] == "HTML"
    assert client.is_authorised({"message": {"chat": {"id": 42}}})
    assert not client.is_authorised({"message": {"chat": {"id": 43}}})
    assert not client.is_authorised({})


def test_client_errors_never_contain_the_token():
    def request(url, **kwargs):
        raise HttpError("POST https://api.telegram.org/bot***/sendMessage failed")

    client = TelegramClient("123:secret", "42", request=request)
    with pytest.raises(TelegramError) as info:
        client.send("x")
    assert "secret" not in str(info.value)
    with pytest.raises(TelegramError):
        TelegramClient(None, None).send("x")
    with pytest.raises(TelegramError, match="denied"):
        TelegramClient(
            "t", "1", request=lambda *a, **k: {"ok": False, "description": "denied"}
        ).send("x")


# ------------------------------------------------------- reminder / follow-up
def test_important_events():
    assert is_important(nfp())
    assert not is_important(nfp().model_copy(update={"kind": "fomc_presser"}))
    assert not is_important(nfp().model_copy(update={"kind": "other", "impact": "Low"}))


def test_reminder_sent_once_with_scenarios_and_vix(cfg, seeded):
    prices = {i.yahoo_symbol: 100.0 for i in cfg.instruments} | {"EURUSD=X": 1.16}
    scenarios = FakeScenarios(seeded)
    service, telegram, _ = make(cfg, seeded, prices, scenarios)

    assert service.job_events(NOW - timedelta(minutes=5)) == []  # too early
    assert service.job_events(NOW + timedelta(minutes=1)) == ["reminder:nfp-2026-12-04"]
    assert service.job_events(NOW + timedelta(minutes=2)) == []  # only once
    assert len(telegram.sent) == 1 and scenarios.calls == 1
    text = telegram.sent[0]
    assert "In 59 Minuten" in text and "US-Arbeitsmarkt" in text
    assert "Erwartung 92K" in text and "Vorwert 119K" in text
    assert "Stellen &gt; 150K" in text and "100 %" in text and "Schätzung" in text
    assert "VIX" in text and "keine Anlageberatung" in text
    assert seeded.get_snapshots("nfp-2026-12-04")["^GSPC"] == {"before": 100.0}
    assert seeded.get_meta("heartbeat")


def test_reminder_retried_when_telegram_fails(cfg, seeded):
    service, telegram, _ = make(cfg, seeded, {})
    telegram.fail = True
    assert service.job_events(NOW + timedelta(minutes=1)) == []
    telegram.fail = False
    assert service.job_events(NOW + timedelta(minutes=2)) == ["reminder:nfp-2026-12-04"]
    assert "Keine Szenarien" in telegram.sent[0]


def test_followup_reports_reaction_and_classification(cfg, seeded):
    prices = {i.yahoo_symbol: 100.0 for i in cfg.instruments} | {"EURUSD=X": 1.16}
    service, telegram, table = make(cfg, seeded, prices, FakeScenarios(seeded))
    service.job_events(NOW + timedelta(minutes=1))
    table["^GSPC"] = 101.5
    table["EURUSD=X"] = 1.1542

    assert service.job_events(NFP_TIME + timedelta(minutes=30)) == []  # not yet
    assert service.job_events(NFP_TIME + timedelta(minutes=91)) == ["followup:nfp-2026-12-04"]
    assert service.job_events(NFP_TIME + timedelta(minutes=95)) == []
    text = telegram.sent[-1]
    assert "91 Minuten danach" in text and "Ist: <b>120K</b>" in text
    assert "über Erwartung" in text and "Deutlich &lt;über&gt; Erwartung." in text
    assert "S&amp;P 500: 100,00 → 101,50 (<b>+1,50 %</b>)" in text
    assert "(<b>-0,50 %</b>)" in text
    outcome = seeded.get_outcome("nfp-2026-12-04")
    sp = next(r for r in outcome["reactions"] if r["symbol"] == "^GSPC")
    assert sp["change_pct"] == pytest.approx(1.5)
    assert outcome["ai"]["abweichung"] == "ueber_erwartung"


def test_followup_without_ai_never_invents_an_actual(cfg, seeded):
    service, telegram, _ = make(cfg, seeded, {})
    assert service.job_events(NFP_TIME + timedelta(minutes=91)) == ["followup:nfp-2026-12-04"]
    assert "nicht erfasst" in telegram.sent[0] and "Keine Kursreaktion" in telegram.sent[0]
    assert service.job_events(NFP_TIME + timedelta(hours=13)) == []  # too old


# ------------------------------------------------------------ morning brief
def test_morning_brief_once_per_day(cfg, seeded):
    service, telegram, _ = make(cfg, seeded)
    morning = datetime(2026, 12, 4, 6, 30, tzinfo=UTC)
    assert service.job_morning(morning) is True
    assert service.job_morning(morning + timedelta(minutes=5)) is False
    text = telegram.sent[0]
    assert "Morgen-Brief 04.12.2026" in text and "<b>14:30</b> US-Arbeitsmarkt" in text
    assert "VIX" in text and "nahe an Zonen" in text


def test_near_zone_lines_only_within_threshold(cfg, seeded):
    report = pipeline.load_zone_reports(cfg, seeded)["BTC-EUR"]
    zone = report.buy_zones[0]
    zone.distance_pct, zone.side = -1.2, "below"
    for other in report.buy_zones[1:] + report.target_zones:
        other.distance_pct = 25.0
    lines = msg.near_zone_lines({"BTC-EUR": report}, 3.0)
    assert len(lines) == 1 and "Bitcoin" in lines[0] and "-1,2 %" in lines[0]


# -------------------------------------------------------------- zone alerts
def test_zone_reached_alert_once_per_zone_and_day(cfg, seeded):
    report = pipeline.load_zone_reports(cfg, seeded)["BTC-EUR"]
    zone = report.buy_zones[0]
    service, telegram, _ = make(cfg, seeded, {"BTC-EUR": zone.mid})
    sent = service.job_zone_alerts(NOW)
    assert len(sent) == 1 and ":reached:2026-12-04" in sent[0]
    assert service.job_zone_alerts(NOW + timedelta(minutes=15)) == []
    assert "erreicht" in telegram.sent[0] and zone.label in telegram.sent[0]
    assert len(service.job_zone_alerts(NOW + timedelta(days=1))) == 1  # next day again


def test_invalidation_alert(cfg, seeded):
    report = pipeline.load_zone_reports(cfg, seeded)["BTC-EUR"]
    assert report.invalidation
    service, telegram, _ = make(cfg, seeded, {"BTC-EUR": report.invalidation * 0.97})
    sent = service.job_zone_alerts(NOW)
    assert "zone:BTC-EUR:invalidation:2026-12-04" in sent
    assert any("Invalidierungslevel" in t and "gebrochen" in t for t in telegram.sent)
    cfg.notify.zone_alerts = False
    assert service.job_zone_alerts(NOW + timedelta(days=1)) == []


def test_zone_confirmed_by_daily_close_back_above(cfg, seeded, btc):
    report = pipeline.load_zone_reports(cfg, seeded)["BTC-EUR"]
    zone = report.buy_zones[0]
    day = btc.index[-1] + pd.Timedelta(days=1)
    bar = pd.DataFrame(
        {
            "open": [zone.high * 1.02],
            "high": [zone.high * 1.04],
            "low": [zone.mid],
            "close": [zone.high * 1.03],
            "volume": [1.0],
        },
        index=[day],
    )
    seeded.save_prices("BTC-EUR", "1d", bar)
    service, telegram, _ = make(cfg, seeded)
    while_open = day.to_pydatetime() + timedelta(hours=12)
    assert service.check_confirmations(while_open) == []  # bar not finished
    sent = service.check_confirmations(day.to_pydatetime() + timedelta(days=1, hours=1))
    assert len(sent) == 1 and ":confirmed:" in sent[0]
    assert "bestätigt" in telegram.sent[0]
    assert service.check_confirmations(day.to_pydatetime() + timedelta(days=1, hours=2)) == []


def test_last_completed_bar_respects_market_hours(gspc):
    last = gspc.index[-1]
    midday = last.to_pydatetime().replace(hour=15)
    evening = last.to_pydatetime().replace(hour=22, minute=30)
    assert _last_completed_bar(gspc, "index", midday).name == gspc.index[-2]
    assert _last_completed_bar(gspc, "index", evening).name == last
    assert _last_completed_bar(gspc.iloc[:0], "index", midday) is None


# ----------------------------------------------------------------- commands
def test_commands(cfg, seeded):
    service, _, _ = make(cfg, seeded)
    assert "US-Arbeitsmarkt" in service.handle_command("/heute", NOW)
    week = service.handle_command("/woche@radar_bot", NOW)
    assert "04.12. 14:30" in week
    assert "VIX/16" in service.handle_command("/vix", NOW)
    status = service.handle_command("/status", NOW)
    assert "Telegram: ok" in status and "KI: nicht verfügbar" in status
    overview = service.handle_command("/zonen", NOW)
    assert "Bitcoin" in overview and "S&amp;P 500" in overview
    detail = service.handle_command("/zonen btc", NOW)
    assert "Kaufzonen" in detail and "Invalidierung" in detail
    assert "Unbekanntes Instrument" in service.handle_command("/zonen <x>", NOW)
    assert "noch keine Zonen" in service.handle_command("/zonen ETH", NOW)
    assert "/heute" in service.handle_command("/start", NOW)
    for cmd in ("/heute", "/woche", "/zonen", "/zonen BTC", "/hilfe"):
        assert "keine Anlageberatung" in service.handle_command(cmd, NOW)


def test_polling_answers_only_the_configured_chat(cfg, seeded):
    import threading

    service, telegram, _ = make(cfg, seeded)
    stop = threading.Event()
    batches = [
        [
            {"update_id": 1, "message": {"chat": {"id": 99}, "text": "/vix"}},
            {"update_id": 2, "message": {"chat": {"id": 42}, "text": "hello"}},
            {"update_id": 3, "message": {"chat": {"id": 42}, "text": "/vix"}},
        ]
    ]
    offsets = []

    def get_updates(offset, poll_seconds=25):
        offsets.append(offset)
        if batches:
            return batches.pop()
        stop.set()
        return []

    telegram.get_updates = get_updates
    telegram.is_authorised = lambda u: str(u["message"]["chat"]["id"]) == telegram.chat_id
    poll_commands(telegram, service, stop, poll_seconds=0)
    assert len(telegram.sent) == 1 and "VIX" in telegram.sent[0]
    assert offsets == [None, 4]


# ------------------------------------------------------------ scheduler / CLI
def test_scheduler_jobs_use_configured_times(cfg, seeded):
    service, _, _ = make(cfg, seeded)
    scheduler = build_scheduler(cfg, service)
    jobs = {job.id: job for job in scheduler.get_jobs()}
    assert set(jobs) == {"events", "update", "zone_alerts", "morning", "daily"}
    assert str(scheduler.timezone) == "Europe/Berlin"
    fields = {f.name: str(f) for f in jobs["morning"].trigger.fields}
    assert (fields["hour"], fields["minute"]) == ("7", "30")
    assert jobs["update"].trigger.interval == timedelta(minutes=cfg.schedule.update_minutes)


def test_job_update_renders_dashboard(cfg, seeded):
    service, _, _ = make(cfg, seeded)
    assert service.job_update(NOW) == {"ok": True}
    assert (cfg.site_path / "index.html").exists()


def test_health_command(cfg, seeded, monkeypatch):
    runner = CliRunner()
    args = ["health", "--config", str(cfg.base_dir / "config.yaml")]
    seeded.close()
    assert runner.invoke(app, args).exit_code == 1
    from market_radar.data.store import Store

    store = Store(cfg.db_path)
    store.set_meta("heartbeat", datetime.now(UTC).isoformat())
    store.close()
    result = runner.invoke(app, args)
    assert result.exit_code == 0 and "healthy" in result.output


def test_notify_test_fails_cleanly_without_credentials(cfg, monkeypatch):
    for name in ("TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    result = CliRunner().invoke(app, ["notify-test", "--config", str(cfg.base_dir / "config.yaml")])
    assert result.exit_code == 1
