"""Scenario generation with the Claude API: strict schema, validation, cache, cost limit.

Per event and day at most one successful generation is stored (SQLite cache).
Every API response is added to the daily cost estimate; once the configured
limit is reached no further calls are made that day.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from typing import Any, TypeVar
from zoneinfo import ZoneInfo

import anthropic
from pydantic import BaseModel

from ..config import Config, Secrets
from ..data.calendar import PARENT_KIND, Event
from ..data.store import Store
from .schema import ErgebnisAntwort, SzenarioAntwort, validate_scenarios

log = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

FALLBACK_BETA = "server-side-fallback-2026-07-01"
# Models that support the server-side refusal fallback.
FALLBACK_MODELS = {
    "claude-opus-5-5",
    "claude-opus-5",
    "claude-sonnet-5-5",
    "claude-fable-5-2",
    "claude-fable-5-1",
}
MAX_PAUSED_TURNS = 4

SYSTEM_PROMPT = """\
Du bist Makro-Analyst für ein privates Markt-Dashboard. Du bekommst einen Wirtschaftstermin \
mit Konsens und Vorwert, die aktuelle Marktlage (VIX, Kurse, ATR) und die historische \
Kursreaktion auf frühere Termine desselben Typs.

Erstelle 3 bis 4 klar unterscheidbare Szenarien für den Ausgang des Termins. Die Szenarien \
decken zusammen alle realistischen Ausgänge ab; ihre Wahrscheinlichkeiten ergeben zusammen \
genau 100 %.

Zur Quelle der Wahrscheinlichkeit:
- "markt": nur wenn die Zahl aus aktuellem Markt-Pricing stammt, das du per Websuche gefunden \
hast (z. B. CME FedWatch für Fed-Entscheide, OIS-/Geldmarkt-Pricing für die EZB). Nenne die \
Herkunft im Feld quellen_hinweis.
- "schaetzung": in allen anderen Fällen, also auch bei Konjunkturdaten wie Arbeitsmarkt oder \
Inflation, für die es kein direktes Markt-Pricing gibt.
Hast du keine Websuche oder findest du nichts Belastbares, kennzeichne alles als "schaetzung".

Zur Reaktion: Beschreibe, wie die genannten Instrumente eher reagieren, und orientiere die \
Größenordnung an den mitgelieferten historischen Spannen und an der aus dem VIX abgeleiteten \
Tagesbewegung. "tendenz" ist die Richtung für Aktienindizes: "long", "short" oder "abwarten", \
wenn das Szenario kein klares Bild ergibt. Unter betroffene_instrumente stehen nur Symbole aus \
der mitgelieferten Instrumentenliste.

Schreibe alle Texte auf Deutsch, knapp und konkret. Das sind Szenarien zur Orientierung, keine \
Prognosen und keine Anlageberatung; formuliere entsprechend ("eher", "wahrscheinlich") und \
nenne keine Handlungsaufforderungen.
"""

OUTCOME_SYSTEM_PROMPT = """\
Du bist Makro-Analyst für ein privates Markt-Dashboard. Ein Wirtschaftstermin ist gerade \
gelaufen. Du bekommst Konsens und Vorwert, falls vorhanden den Ist-Wert, die vorab erstellten \
Szenarien und die Kursreaktion der Instrumente (Kurs vorher, Kurs nachher).

Ordne das Ergebnis ein: Lag der Ist-Wert über oder unter der Erwartung, welches der Szenarien \
ist eingetreten, und passt die Kursreaktion dazu? Fehlt der Ist-Wert, suche ihn per Websuche; \
findest du ihn nicht, setze ist_wert auf "unbekannt" und abweichung auf "unklar". Erfinde \
keinen Ist-Wert.

Schreibe auf Deutsch, knapp und sachlich. Keine Prognose, keine Anlageberatung.
"""


class ScenarioError(RuntimeError):
    """Scenario generation failed (API error, refusal, invalid answer)."""


class CostLimitReached(ScenarioError):
    pass


class ScenarioService:
    def __init__(
        self,
        cfg: Config,
        store: Store,
        secrets: Secrets | None = None,
        client: Any | None = None,
    ):
        self.cfg, self.store = cfg, store
        self._client = client
        self._api_key = secrets.anthropic_api_key if secrets else None

    # ------------------------------------------------------------ plumbing
    @property
    def client(self) -> Any:
        if self._client is None:
            # Without an explicit key the SDK resolves credentials from the environment.
            self._client = (
                anthropic.Anthropic(api_key=self._api_key)
                if self._api_key
                else anthropic.Anthropic()
            )
        return self._client

    def today(self) -> str:
        return datetime.now(ZoneInfo(self.cfg.timezone)).date().isoformat()

    def remaining_budget(self, day: str) -> float:
        return self.cfg.ai.daily_cost_limit_usd - self.store.ai_cost(day)

    def _track(self, response: Any, day: str) -> float:
        usage = getattr(response, "usage", None)
        if usage is None:
            return 0.0
        ai = self.cfg.ai
        tokens_in = (
            (getattr(usage, "input_tokens", 0) or 0)
            + (getattr(usage, "cache_creation_input_tokens", 0) or 0)
            + (getattr(usage, "cache_read_input_tokens", 0) or 0)
        )
        tokens_out = getattr(usage, "output_tokens", 0) or 0
        cost = (
            tokens_in * ai.price_input_per_mtok / 1e6 + tokens_out * ai.price_output_per_mtok / 1e6
        )
        cost += _searches(response) * ai.price_per_web_search
        self.store.add_ai_usage(day, tokens_in, tokens_out, cost)
        return cost

    def _parse_call(
        self, system: str, messages: list[dict], output_model: type[T], use_search: bool, day: str
    ) -> tuple[Any, float, int]:
        """One structured request, following paused server-tool turns.

        Returns ``(response, cost, web searches)``.
        """
        ai = self.cfg.ai
        kwargs: dict[str, Any] = {
            "model": ai.model,
            "max_tokens": ai.max_tokens,
            "system": system,
            "messages": list(messages),
            "output_format": output_model,
        }
        if ai.effort:
            kwargs["output_config"] = {"effort": ai.effort}
        if use_search:
            kwargs["tools"] = [
                {
                    "type": ai.web_search_tool,
                    "name": "web_search",
                    "max_uses": ai.web_search_max_uses,
                }
            ]
        api = self.client.messages
        if ai.refusal_fallback and ai.model in FALLBACK_MODELS:
            api = self.client.beta.messages
            kwargs.update(betas=[FALLBACK_BETA], fallbacks="default")
        cost = 0.0
        searches = 0
        for _ in range(MAX_PAUSED_TURNS):
            response = api.parse(**kwargs)
            cost += self._track(response, day)
            searches += _searches(response)
            if response.stop_reason != "pause_turn":
                break
            # A long server-tool turn paused: send it back so the server continues it.
            kwargs["messages"] = [
                *kwargs["messages"],
                {"role": "assistant", "content": response.content},
            ]
        return response, cost, searches

    def _structured(
        self, system: str, user_text: str, output_model: type[T], day: str, validate=None
    ) -> tuple[T, dict]:
        """Request a validated structured answer; re-ask when validation fails."""
        ai = self.cfg.ai
        use_search = ai.use_web_search
        messages: list[dict] = [{"role": "user", "content": user_text}]
        total_cost, total_searches, problems = 0.0, 0, ["keine Antwort"]
        for attempt in range(ai.max_retries + 1):
            if self.remaining_budget(day) <= 0:
                raise CostLimitReached(
                    f"daily AI cost limit of ${ai.daily_cost_limit_usd:.2f} reached"
                )
            try:
                response, cost, searches = self._parse_call(
                    system, messages, output_model, use_search, day
                )
            except anthropic.BadRequestError as exc:
                if use_search:  # e.g. web search not enabled for this model or organisation
                    log.warning("request with web search rejected (%s); retrying without", exc)
                    use_search = False
                    continue
                raise ScenarioError(f"bad request: {exc}") from exc
            except (anthropic.AuthenticationError, anthropic.PermissionDeniedError) as exc:
                raise ScenarioError("Anthropic API credentials missing or not permitted") from exc
            except anthropic.RateLimitError as exc:
                raise ScenarioError("Anthropic API rate limit reached") from exc
            except anthropic.APIStatusError as exc:
                raise ScenarioError(f"Anthropic API error {exc.status_code}") from exc
            except anthropic.APIConnectionError as exc:
                raise ScenarioError("Anthropic API not reachable") from exc
            total_cost += cost
            total_searches += searches
            if response.stop_reason == "refusal":
                raise ScenarioError("the model declined the request")
            parsed = getattr(response, "parsed_output", None)
            if parsed is None:
                problems = [f"Antwort unvollständig (stop_reason={response.stop_reason})."]
            else:
                problems = validate(parsed) if validate else []
                if not problems:
                    info = {
                        "model": getattr(response, "model", ai.model),
                        "web_search_used": total_searches > 0,
                        "cost_usd": round(total_cost, 5),
                        "attempts": attempt + 1,
                    }
                    return parsed, info
            log.warning("AI answer rejected (attempt %d): %s", attempt + 1, "; ".join(problems))
            messages = [
                *messages,
                {"role": "assistant", "content": response.content},
                {
                    "role": "user",
                    "content": "Deine Antwort ist so nicht verwendbar: "
                    + " ".join(problems)
                    + " Bitte liefere die vollständige, korrigierte Antwort.",
                },
            ]
        raise ScenarioError("no valid answer after retries: " + " ".join(problems))

    # ----------------------------------------------------------- scenarios
    def scenarios_for(
        self, event: Event, context: dict, day: str | None = None, force: bool = False
    ) -> dict | None:
        """Scenarios for ``event``: cached per day, otherwise generated (may raise)."""
        day = day or self.today()
        if not force:
            cached = self.store.get_scenarios(event.id, day)
            if cached:
                return cached
        if not self.cfg.ai.enabled:
            return None
        user_text = "Erstelle die Szenarien für diesen Termin.\n\n" + json.dumps(
            context, ensure_ascii=False, indent=1, default=str
        )
        answer, info = self._structured(
            SYSTEM_PROMPT,
            user_text,
            SzenarioAntwort,
            day,
            validate=lambda a: validate_scenarios(a, self.cfg.ai.probability_tolerance),
        )
        if not info["web_search_used"]:
            # No research happened, so nothing can honestly be labelled as market pricing.
            for szenario in answer.szenarien:
                szenario.quelle = "schaetzung"
        payload = {
            "event_id": event.id,
            "day": day,
            **info,
            "created_at": datetime.now(ZoneInfo(self.cfg.timezone)).isoformat(timespec="seconds"),
            "antwort": answer.model_dump(),
        }
        self.store.save_scenarios(event.id, day, info["model"], payload, info["cost_usd"])
        return payload

    def cached_scenarios(self, event: Event) -> dict | None:
        """Most recent stored scenarios (press conferences share the decision's)."""
        parent = PARENT_KIND.get(event.kind)
        candidates = [event.id]
        if parent:
            candidates.append(event.id.replace(event.kind, parent, 1))
        for event_id in candidates:
            found = self.store.get_scenarios(event_id)
            if found:
                return found
        return None

    # ------------------------------------------------------------- outcome
    def classify_outcome(self, event: Event, context: dict, day: str | None = None) -> dict | None:
        """AI classification of a released event. Stored once per event."""
        existing = self.store.get_outcome(event.id)
        if existing and existing.get("ai"):
            return existing["ai"]
        if not self.cfg.ai.enabled:
            return None
        day = day or self.today()
        user_text = "Ordne das Ergebnis dieses Termins ein.\n\n" + json.dumps(
            context, ensure_ascii=False, indent=1, default=str
        )
        answer, info = self._structured(OUTCOME_SYSTEM_PROMPT, user_text, ErgebnisAntwort, day)
        if not info["web_search_used"] and not event.actual:
            answer.ist_wert, answer.abweichung = "unbekannt", "unklar"
        return {**info, **answer.model_dump()}


def _searches(response: Any) -> int:
    usage = getattr(response, "usage", None)
    server = getattr(usage, "server_tool_use", None)
    return int(getattr(server, "web_search_requests", 0) or 0)
