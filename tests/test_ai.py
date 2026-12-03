from types import SimpleNamespace

import anthropic
import httpx2 as httpx
import pytest

from market_radar.ai import context as ctx
from market_radar.ai.scenarios import (
    FALLBACK_BETA,
    CostLimitReached,
    ScenarioError,
    ScenarioService,
)
from market_radar.ai.schema import ErgebnisAntwort, Szenario, SzenarioAntwort, validate_scenarios
from market_radar.data import calendar as cal

DAY = "2026-12-03"


def make_answer(probabilities=(50, 30, 20), quelle="markt"):
    return SzenarioAntwort(
        szenarien=[
            Szenario(
                ergebnis_beschreibung=f"Ausgang {i}",
                wahrscheinlichkeit_prozent=p,
                quelle=quelle,
                erwartete_reaktion="Indizes eher fester",
                tendenz="long",
                betroffene_instrumente=["^GSPC"],
                begruendung="Test",
            )
            for i, p in enumerate(probabilities, 1)
        ],
        zusammenfassung="Kurz",
        quellen_hinweis="CME FedWatch",
    )


def make_response(parsed, *, searches=0, stop_reason="end_turn", tokens=(1000, 500)):
    usage = SimpleNamespace(
        input_tokens=tokens[0],
        output_tokens=tokens[1],
        cache_creation_input_tokens=0,
        cache_read_input_tokens=0,
        server_tool_use=SimpleNamespace(web_search_requests=searches),
    )
    return SimpleNamespace(
        parsed_output=parsed,
        stop_reason=stop_reason,
        usage=usage,
        model="claude-opus-5-5",
        content=[SimpleNamespace(type="text", text="{}")],
    )


class FakeMessages:
    def __init__(self, outcomes):
        self.outcomes, self.calls = list(outcomes), []

    def parse(self, **kwargs):
        self.calls.append(kwargs)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class FakeClient:
    """Stands in for anthropic.Anthropic; the same queue serves both namespaces."""

    def __init__(self, outcomes):
        self.messages = FakeMessages(outcomes)
        self.beta = SimpleNamespace(messages=self.messages)

    @property
    def calls(self):
        return self.messages.calls


def api_error(cls, status):
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    return cls("boom", response=httpx.Response(status, request=request), body=None)


@pytest.fixture()
def event(cfg):
    return next(
        e for e in cal.load_manual_events(cfg.events_path, cfg.timezone) if e.kind == "fomc"
    )


def service(cfg, store, outcomes):
    client = FakeClient(outcomes)
    return ScenarioService(cfg, store, client=client), client


# ------------------------------------------------------------------ schema
def test_validate_scenarios():
    assert validate_scenarios(make_answer((50, 30, 20)), 3) == []
    assert validate_scenarios(make_answer((50, 30, 18)), 3) == []  # within tolerance
    problems = validate_scenarios(make_answer((50, 30, 10)), 3)
    assert problems and "90" in problems[0]
    assert validate_scenarios(make_answer((100,)), 3)  # too few scenarios
    assert validate_scenarios(make_answer((120, -20)), 3)


# --------------------------------------------------------------- scenarios
def test_scenarios_generated_cached_and_tracked(cfg, store, event):
    svc, client = service(cfg, store, [make_response(make_answer(), searches=2)])
    payload = svc.scenarios_for(event, {"termin": "x"}, day=DAY)
    assert payload["web_search_used"] and payload["attempts"] == 1
    assert [s["quelle"] for s in payload["antwort"]["szenarien"]] == ["markt"] * 3
    call = client.calls[0]
    assert call["model"] == "claude-opus-5-5" and call["output_format"] is SzenarioAntwort
    assert call["tools"][0]["type"] == "web_search_20260209"
    assert call["betas"] == [FALLBACK_BETA] and call["fallbacks"] == "default"
    assert "thinking" not in call and "temperature" not in call
    # 1000 in * $4/M + 500 out * $20/M + 2 searches * $0.01
    assert store.ai_cost(DAY) == pytest.approx(0.004 + 0.010 + 0.02)
    # Second request on the same day is served from SQLite: no further API call.
    again = svc.scenarios_for(event, {"termin": "x"}, day=DAY)
    assert again == payload and len(client.calls) == 1
    assert svc.cached_scenarios(event)["event_id"] == event.id


def test_retry_when_probabilities_do_not_sum_to_100(cfg, store, event):
    svc, client = service(
        cfg, store, [make_response(make_answer((50, 30, 10))), make_response(make_answer())]
    )
    payload = svc.scenarios_for(event, {}, day=DAY)
    assert payload["attempts"] == 2 and len(client.calls) == 2
    retry_messages = client.calls[1]["messages"]
    assert retry_messages[-1]["role"] == "user" and "90 %" in retry_messages[-1]["content"]
    assert retry_messages[-2]["role"] == "assistant"


def test_gives_up_after_max_retries_and_stores_nothing(cfg, store, event):
    bad = [make_response(make_answer((50, 30, 10))) for _ in range(3)]
    svc, client = service(cfg, store, bad)
    with pytest.raises(ScenarioError):
        svc.scenarios_for(event, {}, day=DAY)
    assert len(client.calls) == cfg.ai.max_retries + 1
    assert store.get_scenarios(event.id, DAY) is None
    assert store.ai_cost(DAY) > 0  # failed attempts still count towards the limit


def test_without_web_search_everything_is_an_estimate(cfg, store, event):
    svc, _ = service(cfg, store, [make_response(make_answer(quelle="markt"), searches=0)])
    payload = svc.scenarios_for(event, {}, day=DAY)
    assert not payload["web_search_used"]
    assert {s["quelle"] for s in payload["antwort"]["szenarien"]} == {"schaetzung"}


def test_falls_back_when_web_search_is_rejected(cfg, store, event):
    svc, client = service(
        cfg, store, [api_error(anthropic.BadRequestError, 400), make_response(make_answer())]
    )
    payload = svc.scenarios_for(event, {}, day=DAY)
    assert "tools" in client.calls[0] and "tools" not in client.calls[1]
    assert {s["quelle"] for s in payload["antwort"]["szenarien"]} == {"schaetzung"}


def test_pause_turn_is_resumed(cfg, store, event):
    paused = make_response(None, searches=1, stop_reason="pause_turn")
    svc, client = service(cfg, store, [paused, make_response(make_answer(), searches=1)])
    payload = svc.scenarios_for(event, {}, day=DAY)
    assert payload["attempts"] == 1 and payload["web_search_used"]
    assert client.calls[1]["messages"][-1]["role"] == "assistant"


def test_cost_limit_blocks_calls(cfg, store, event):
    store.add_ai_usage(DAY, 0, 0, cfg.ai.daily_cost_limit_usd)
    svc, client = service(cfg, store, [make_response(make_answer())])
    with pytest.raises(CostLimitReached):
        svc.scenarios_for(event, {}, day=DAY)
    assert client.calls == []


def test_api_errors_and_refusal_become_scenario_errors(cfg, store, event):
    for outcome in (
        api_error(anthropic.AuthenticationError, 401),
        api_error(anthropic.RateLimitError, 429),
        api_error(anthropic.InternalServerError, 500),
        make_response(None, stop_reason="refusal"),
    ):
        svc, _ = service(cfg, store, [outcome])
        with pytest.raises(ScenarioError):
            svc.scenarios_for(event, {}, day=DAY)


def test_disabled_ai_and_other_models(cfg, store, event):
    cfg.ai.enabled = False
    svc, client = service(cfg, store, [])
    assert svc.scenarios_for(event, {}, day=DAY) is None and client.calls == []
    cfg.ai.enabled, cfg.ai.model, cfg.ai.use_web_search = True, "claude-haiku-4-5", False
    cfg.ai.effort = "low"
    svc, client = service(cfg, store, [make_response(make_answer())])
    svc.scenarios_for(event, {}, day=DAY)
    call = client.calls[0]
    assert "fallbacks" not in call and "tools" not in call
    assert call["output_config"] == {"effort": "low"}


def test_press_conference_uses_the_decisions_scenarios(cfg, store, event):
    svc, _ = service(cfg, store, [make_response(make_answer(), searches=1)])
    svc.scenarios_for(event, {}, day=DAY)
    presser = next(
        e for e in cal.load_manual_events(cfg.events_path, cfg.timezone) if e.kind == "fomc_presser"
    )
    assert svc.cached_scenarios(presser)["event_id"] == event.id


def test_classify_outcome_never_invents_an_actual(cfg, store, event):
    answer = ErgebnisAntwort(
        ist_wert="4,25 %", abweichung="im_rahmen", eingetretenes_szenario=1, einordnung="Text"
    )
    svc, _ = service(cfg, store, [make_response(answer.model_copy(), searches=0)])
    result = svc.classify_outcome(event, {}, day=DAY)
    assert result["ist_wert"] == "unbekannt" and result["abweichung"] == "unklar"
    svc, _ = service(cfg, store, [make_response(answer, searches=1)])
    assert svc.classify_outcome(event, {}, day=DAY)["ist_wert"] == "4,25 %"


# ----------------------------------------------------------------- context
def test_scenario_context(cfg, store, event, gspc, vix, gdaxi):
    store.save_prices("^GSPC", "1d", gspc)
    store.save_prices("^GDAXI", "1d", gdaxi)
    store.save_prices("^VIX", "1d", vix)
    context = ctx.scenario_context(cfg, store, event)
    assert context["termin"]["zeit_lokal"] == "2026-12-09 20:00"
    assert context["termin"]["typ"] == "Fed-Zinsentscheid"
    assert context["marktlage"]["vix"]["erwartete_tagesbewegung_prozent"] == pytest.approx(
        1.31, abs=0.01
    )
    symbols = [i["symbol"] for i in context["marktlage"]["instrumente"]]
    assert symbols == ["^GDAXI", "^GSPC"]
    history = context["historische_reaktion"]
    assert history["anzahl_termine"] >= 15
    dax = next(r for r in history["reaktionen"] if r["symbol"] == "^GDAXI")
    assert dax["folgetag"] is True and dax["tagesspanne_median_prozent"] > 0
    assert "BTC-EUR" in context["instrumentenliste"]


# ---------------------------------------------------------------- pipeline
def test_pipeline_generates_once_per_event_and_reports_errors(cfg, store, gspc, vix):
    from datetime import UTC, datetime

    from market_radar import pipeline

    store.save_prices("^GSPC", "1d", gspc)
    store.save_prices("^VIX", "1d", vix)
    store.upsert_events(cal.load_manual_events(cfg.events_path, cfg.timezone))
    now = datetime(2026, 12, 3, 14, 0, tzinfo=UTC)
    # nfp, fomc and us_cpi are within 7 days; press conferences get no own scenarios.
    outcomes = [
        make_response(make_answer(), searches=1),
        api_error(anthropic.InternalServerError, 500),
        make_response(make_answer(), searches=1),
    ]
    svc, client = service(cfg, store, outcomes)
    status = pipeline.generate_scenarios(cfg, store, svc, now=now)
    assert status["generated"] == ["nfp-2026-12-04", "us_cpi-2026-12-10"]
    assert list(status["errors"]) == ["fomc-2026-12-09"]
    assert len(client.calls) == 3
    assert store.get_meta("ai_status")["errors"]
    # A second run only retries the failed event.
    svc, client = service(cfg, store, [make_response(make_answer(), searches=1)])
    status = pipeline.generate_scenarios(cfg, store, svc, now=now)
    assert status["generated"] == ["fomc-2026-12-09"] and len(client.calls) == 1
