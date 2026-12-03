from datetime import UTC, datetime

import pandas as pd
import pytest
import requests

from market_radar import pipeline
from market_radar.data import calendar as cal
from market_radar.data import prices as px
from market_radar.http import HttpError, request_json

from .conftest import load_json


# ------------------------------------------------------------------ prices
def test_parse_chart_json_real_sample():
    frame = px.parse_chart_json(load_json("yahoo_chart_btc_eur_1mo.json"))
    assert list(frame.columns) == px.COLUMNS
    assert len(frame) >= 20 and frame.index.tz is not None
    assert (frame["high"] >= frame["low"]).all()


def test_parse_chart_json_error_and_nulls():
    with pytest.raises(px.PriceError):
        px.parse_chart_json({"chart": {"result": None, "error": {"description": "No data"}}})
    payload = {
        "chart": {
            "result": [
                {
                    "timestamp": [1, 86401],
                    "indicators": {
                        "quote": [
                            {
                                "open": [1.0, None],
                                "high": [2.0, None],
                                "low": [0.5, None],
                                "close": [1.5, None],
                                "volume": [10, None],
                            }
                        ]
                    },
                }
            ]
        }
    }
    assert len(px.parse_chart_json(payload)) == 1


def test_divide_series_forward_fills_weekend(eurusd):
    days = pd.date_range("2026-11-20", "2026-11-24", tz="UTC")  # includes a weekend
    usd = pd.DataFrame(
        {"open": 2.0, "high": 2.2, "low": 1.8, "close": 2.0, "volume": 1.0}, index=days
    )
    eur = px.divide_series(usd, eurusd)
    assert len(eur) == len(days)
    rate = eurusd["close"].loc[:"2026-11-20"].iloc[-1]
    assert eur["close"].iloc[1] == pytest.approx(2.0 / rate)


def test_load_instrument_synthetic_pair(cfg, eurusd):
    calls = []

    def fake_fetch(symbol, range_, interval):
        calls.append(symbol)
        if symbol == "EURUSD=X":
            return eurusd
        idx = eurusd.index[-5:]
        return pd.DataFrame(
            {"open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 0.0}, index=idx
        )

    frame = px.load_instrument(cfg, cfg.instrument("SUI-EUR"), fetch=fake_fetch)
    assert calls == ["SUI20947-USD", "EURUSD=X"]
    assert frame["close"].iloc[-1] == pytest.approx(1 / eurusd["close"].iloc[-1])


def test_to_weekly(btc):
    weekly = px.to_weekly(btc)
    assert len(weekly) < len(btc) / 6.5
    week = btc.loc["2026-11-23":"2026-11-29"]
    row = weekly.loc["2026-11-29"]
    assert row["high"] == week["high"].max() and row["close"] == week["close"].iloc[-1]


def test_fetch_history_falls_back(monkeypatch, btc):
    monkeypatch.setattr(px, "fetch_yfinance", lambda *a: (_ for _ in ()).throw(ValueError("x")))
    monkeypatch.setattr(px, "fetch_chart_json", lambda *a: btc)
    assert len(px.fetch_history("BTC-EUR")) == len(btc)
    monkeypatch.setattr(px, "fetch_chart_json", lambda *a: px.empty_frame())
    with pytest.raises(px.PriceError):
        px.fetch_history("BTC-EUR")


# -------------------------------------------------------------------- http
class _Resp:
    def __init__(self, status, body=None):
        self.status_code, self._body = status, body

    def json(self):
        return self._body


class _Session:
    def __init__(self, outcomes):
        self.outcomes, self.calls = list(outcomes), 0

    def request(self, *args, **kwargs):
        self.calls += 1
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def test_request_json_retries_then_succeeds():
    session = _Session([requests.ConnectionError("down"), _Resp(503), _Resp(200, {"ok": 1})])
    delays = []
    assert request_json("https://x.test", session=session, sleep=delays.append) == {"ok": 1}
    assert session.calls == 3 and delays == [1.0, 2.0]


def test_request_json_gives_up_and_masks_token(monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "99999:TOPSECRETTOKEN")
    session = _Session([_Resp(404)])
    with pytest.raises(HttpError) as err:
        request_json("https://api.telegram.org/bot99999:TOPSECRETTOKEN/x", session=session)
    assert "TOPSECRET" not in str(err.value) and session.calls == 1


# ---------------------------------------------------------------- calendar
def test_classify():
    assert cal.classify("Non-Farm Employment Change", "USD") == ("nfp", True)
    assert cal.classify("ADP Non-Farm Employment Change", "USD")[0] == "other"
    assert cal.classify("Unemployment Rate", "CAD")[0] == "other"
    assert cal.classify("Federal Funds Rate", "USD") == ("fomc", True)
    assert cal.classify("ECB Press Conference", "EUR")[0] == "ecb_presser"
    assert cal.classify("Core CPI Flash Estimate y/y", "EUR") == ("ez_cpi", False)
    assert cal.classify("Core CPI m/m", "USD")[0] == "us_cpi"


def test_parse_forex_factory_real_week(cfg):
    events = cal.parse_forex_factory(load_json("ff_calendar_thisweek.json"), cfg)
    by_id = {e.id: e for e in events}
    nfp = by_id["nfp-2026-12-04"]
    assert nfp.title == "Non-Farm Employment Change" and nfp.forecast == "92K"
    assert nfp.local_time(cfg.timezone).strftime("%H:%M") == "14:30"
    assert {d.name for d in nfp.details} == {
        "Non-Farm Employment Change",
        "Unemployment Rate",
        "Average Hourly Earnings m/m",
    }  # grouped, duplicates in the feed removed
    ez = by_id["ez-cpi-2026-12-01".replace("ez-cpi", "ez_cpi")]
    assert ez.title == "CPI Flash Estimate y/y" and ez.forecast == "3.8%"
    assert all(e.currency in ("USD", "EUR") for e in events)


def test_manual_events_and_merge(cfg):
    manual = cal.load_manual_events(cfg.events_path, cfg.timezone)
    fomc = next(e for e in manual if e.kind == "fomc")
    assert fomc.time == datetime(2026, 12, 9, 19, 0, tzinfo=UTC)  # 20:00 Berlin (CET)
    feed = cal.parse_forex_factory(load_json("ff_calendar_thisweek.json"), cfg)
    merged = {e.id: e for e in cal.merge_events(manual, feed)}
    nfp = merged["nfp-2026-12-04"]
    assert nfp.source == "manual+forex_factory"
    assert nfp.forecast == "+90k"  # manual wins
    assert nfp.previous == "165K"  # gap filled from the feed
    assert "fomc-2026-12-09" in merged and "ez_cpi-2026-12-01" in merged


def test_collect_events_survives_feed_failure(cfg):
    def broken(url):
        raise HttpError("boom")

    events, statuses = cal.collect_events(cfg, fetch=broken)
    status = {s.name: s for s in statuses}
    assert status["events.yaml"].ok and not status["forex_factory"].ok
    assert len(events) == 6


def test_collect_events_survives_broken_yaml(cfg):
    cfg.events_path.write_text("events: [ {date: not-a-date} ]", encoding="utf-8")
    events, statuses = cal.collect_events(
        cfg, fetch=lambda url: load_json("ff_calendar_thisweek.json")
    )
    status = {s.name: s for s in statuses}
    assert not status["events.yaml"].ok and status["forex_factory"].ok and events


# ------------------------------------------------------------------- store
def test_store_prices_roundtrip(store, btc):
    assert store.save_prices("BTC-EUR", "1d", btc.tail(50)) == 50
    store.save_prices("BTC-EUR", "1d", btc.tail(60))  # overlapping upsert
    loaded = store.load_prices("BTC-EUR")
    assert len(loaded) == 60
    assert loaded["close"].iloc[-1] == btc["close"].iloc[-1]
    assert store.last_price("BTC-EUR")[1] == btc["close"].iloc[-1]
    assert store.load_prices("NOPE").empty


def test_store_events_keep_actual(store, cfg):
    events = cal.load_manual_events(cfg.events_path, cfg.timezone)
    store.upsert_events(events)
    nfp = events[0].model_copy(update={"actual": "120K"})
    store.upsert_events([nfp])
    store.upsert_events(events)  # refresh without actual must not erase it
    assert store.get_event(nfp.id).actual == "120K"
    found = store.events_between(
        datetime(2026, 12, 9, tzinfo=UTC), datetime(2026, 12, 10, tzinfo=UTC)
    )
    assert [e.kind for e in found] == ["fomc", "fomc_presser"]


def test_store_misc(store):
    assert store.mark_notified("a") is True and store.mark_notified("a") is False
    store.set_meta("k", {"x": 1})
    assert store.get_meta("k") == {"x": 1} and store.get_meta("missing", 5) == 5
    store.add_ai_usage("2026-12-03", 100, 50, 0.01)
    store.add_ai_usage("2026-12-03", 100, 50, 0.02)
    assert store.ai_cost("2026-12-03") == pytest.approx(0.03)
    store.save_zones("BTC-EUR", "2026-12-02", {"v": 1})
    store.save_zones("BTC-EUR", "2026-12-03", {"v": 2})
    assert store.get_zones("BTC-EUR")["v"] == 2
    assert store.get_zones_before("BTC-EUR", "2026-12-03")["v"] == 1
    store.save_snapshot("e", "BTC-EUR", "before", datetime(2026, 12, 3, tzinfo=UTC), 1.0)
    store.save_snapshot("e", "BTC-EUR", "after", datetime(2026, 12, 3, tzinfo=UTC), 2.0)
    assert store.get_snapshots("e") == {"BTC-EUR": {"before": 1.0, "after": 2.0}}


def test_pipeline_update_isolates_failures(cfg, store, btc):
    def fetch(symbol, range_, interval):
        if symbol == "ETH-EUR":
            raise px.PriceError("no data")
        return btc.tail(30)

    errors = pipeline.update_prices(cfg, store, fetch=fetch)
    assert list(errors) == ["ETH-EUR"]
    assert len(store.load_prices("^GSPC")) == 30
    statuses = pipeline.update_events(
        cfg, store, fetch=lambda url: load_json("ff_calendar_thisweek.json")
    )
    assert all(s.ok for s in statuses)
    assert store.get_meta("calendar_status")[0]["ok"] is True
    assert store.get_event("nfp-2026-12-04") is not None
