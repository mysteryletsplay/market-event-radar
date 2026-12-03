"""The jobs behind ``radar serve``: reminders, follow-ups, briefs, alerts, commands.

Every job is a plain method that takes ``now`` so it can be tested without a
scheduler, a network connection or a real Telegram chat. The service only
*reports*; it never places orders.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from .. import pipeline
from ..analysis.zones import Zone, ZoneReport
from ..config import Config
from ..data import prices as px
from ..data.calendar import PARENT_KIND, Event
from ..data.store import Store
from . import messages as msg
from .telegram import TelegramClient, TelegramError

log = logging.getLogger(__name__)

FOLLOWUP_MAX_AGE = timedelta(hours=12)
REACTION_KINDS = ("index", "fx", "vol", "crypto")
SUPPORT_ROLES = ("buy", "support")


def is_important(event: Event) -> bool:
    """Events that get a reminder: high impact or a known kind, but no press conferences."""
    if event.kind in PARENT_KIND:
        return False  # covered by the decision 30-45 minutes earlier
    return event.impact.lower() == "high" or event.kind != "other"


class RadarService:
    def __init__(
        self,
        cfg: Config,
        store: Store,
        telegram: TelegramClient,
        scenarios: Any | None = None,
        *,
        price_fetch: Callable[[str], float] | None = None,
        updater: Callable[[Config, Store], dict] | None = None,
    ):
        self.cfg, self.store, self.telegram = cfg, store, telegram
        self.scenarios = scenarios
        self._price_fetch = price_fetch
        self._updater = updater or pipeline.update_data
        self.tz = ZoneInfo(cfg.timezone)

    # ------------------------------------------------------------- helpers
    def _day(self, now: datetime) -> str:
        return now.astimezone(self.tz).date().isoformat()

    def send(self, text: str) -> bool:
        """Send to Telegram; a failure is logged and never stops a job."""
        if not self.telegram.configured:
            log.warning("Telegram not configured; message not sent: %s", text.split("\n")[0][:80])
            return False
        try:
            self.telegram.send(text)
            return True
        except TelegramError as exc:
            log.error("Telegram send failed: %s", exc)
            return False

    def heartbeat(self, now: datetime | None = None) -> None:
        self.store.set_meta("heartbeat", (now or datetime.now(UTC)).isoformat(timespec="seconds"))

    def _prices(self) -> dict[str, float]:
        return px.current_prices(self.cfg, self._price_fetch)

    def _ai_ready(self) -> bool:
        return bool(self.scenarios) and self.cfg.ai.enabled

    # ---------------------------------------------------------- data jobs
    def job_update(self, now: datetime | None = None) -> dict:
        """Refresh prices, events, zones, scenarios and the dashboard."""
        from ..dashboard.render import render_dashboard

        now = now or datetime.now(UTC)
        result = self._updater(self.cfg, self.store)
        if self._ai_ready():
            try:
                pipeline.generate_scenarios(self.cfg, self.store, self.scenarios, now=now)
            except Exception as exc:  # AI trouble must not block the data refresh
                log.error("scenario generation failed: %s", exc)
        try:
            render_dashboard(self.cfg, self.store, now)
        except Exception as exc:
            log.error("dashboard rendering failed: %s", exc)
        self.check_confirmations(now)
        return result

    # --------------------------------------------------------- event jobs
    def job_events(self, now: datetime | None = None) -> list[str]:
        """Send due reminders and follow-ups. Returns the notification keys sent."""
        now = now or datetime.now(UTC)
        self.heartbeat(now)
        lead = timedelta(minutes=self.cfg.notify.reminder_minutes_before)
        lag = timedelta(minutes=self.cfg.notify.followup_minutes_after)
        sent: list[str] = []
        for event in self.store.events_between(now - FOLLOWUP_MAX_AGE, now + lead):
            if not is_important(event):
                continue
            if now < event.time <= now + lead:
                key = f"reminder:{event.id}"
                if not self.store.was_notified(key) and self._remind(event, now):
                    self.store.mark_notified(key)
                    sent.append(key)
            elif event.time + lag <= now:
                key = f"followup:{event.id}"
                if not self.store.was_notified(key) and self._follow_up(event, now):
                    self.store.mark_notified(key)
                    sent.append(key)
        return sent

    def _snapshot(self, event: Event, phase: str, now: datetime) -> None:
        if any(phase in v for v in self.store.get_snapshots(event.id).values()):
            return
        for symbol, price in self._prices().items():
            self.store.save_snapshot(event.id, symbol, phase, now, price)

    def _scenarios_for(self, event: Event, now: datetime) -> dict | None:
        cached = self.store.get_scenarios(event.id)
        if cached or not self._ai_ready() or not event.backtest_kind:
            return cached
        from ..ai.context import scenario_context

        try:
            context = scenario_context(self.cfg, self.store, event)
            self.scenarios.scenarios_for(event, context, day=self._day(now))
        except Exception as exc:
            log.error("scenarios for %s failed: %s", event.id, exc)
        return self.store.get_scenarios(event.id)

    def _remind(self, event: Event, now: datetime) -> bool:
        self._snapshot(event, "before", now)
        minutes = max(1, round((event.time - now).total_seconds() / 60))
        text = msg.reminder(event, self.cfg, self.store, self._scenarios_for(event, now), minutes)
        return self.send(text)

    def reactions(self, event: Event) -> list[dict]:
        out = []
        snapshots = self.store.get_snapshots(event.id)
        for inst in self.cfg.instruments:
            snap = snapshots.get(inst.symbol, {})
            if inst.kind in REACTION_KINDS and snap.get("before") and snap.get("after"):
                out.append(
                    {
                        "symbol": inst.symbol,
                        "name": inst.name,
                        "before": snap["before"],
                        "after": snap["after"],
                        "change_pct": (snap["after"] / snap["before"] - 1) * 100,
                    }
                )
        return out

    def _follow_up(self, event: Event, now: datetime) -> bool:
        self._snapshot(event, "after", now)
        reactions = self.reactions(event)
        outcome: dict[str, Any] = self.store.get_outcome(event.id) or {}
        minutes = round((now - event.time).total_seconds() / 60)
        basis = f"Kurs vor dem Termin → {minutes} Min. danach"
        outcome.update({"actual": event.actual, "reactions": reactions, "basis": basis})
        if self._ai_ready() and not outcome.get("ai"):
            from ..ai.context import outcome_context

            try:
                context = outcome_context(
                    self.cfg, event, self.store.get_scenarios(event.id), reactions
                )
                outcome["ai"] = self.scenarios.classify_outcome(event, context, day=self._day(now))
            except Exception as exc:
                log.error("outcome classification for %s failed: %s", event.id, exc)
        self.store.save_outcome(event.id, outcome)
        return self.send(msg.followup(event, self.cfg, outcome, minutes))

    # -------------------------------------------------------- morning brief
    def todays_events(self, now: datetime) -> list[Event]:
        local = now.astimezone(self.tz)
        start = local.replace(hour=0, minute=0, second=0, microsecond=0)
        events = self.store.events_between(start, start + timedelta(days=1))
        return [e for e in events if e.impact.lower() == "high" or e.kind != "other"]

    def job_morning(self, now: datetime | None = None) -> bool:
        now = now or datetime.now(UTC)
        if not self.store.mark_notified(f"morning:{self._day(now)}"):
            return False
        reports = pipeline.load_zone_reports(self.cfg, self.store)
        return self.send(
            msg.morning_brief(self.cfg, self.store, self.todays_events(now), reports, now)
        )

    # ----------------------------------------------------------- zone alerts
    def _alert_once(self, key: str, text: str) -> bool:
        """At most one alert per key; the key contains zone and day."""
        if not self.store.mark_notified(key):
            return False
        self.send(text)
        return True

    def job_zone_alerts(self, now: datetime | None = None) -> list[str]:
        """Zone reached / invalidation broken, judged on current prices."""
        now = now or datetime.now(UTC)
        if not self.cfg.notify.zone_alerts:
            return []
        day = self._day(now)
        prices = self._prices()
        sent: list[str] = []
        for symbol, report in pipeline.load_zone_reports(self.cfg, self.store).items():
            price = prices.get(symbol)
            if not price:
                continue
            for zone in report.buy_zones + report.target_zones:
                if zone.low <= price <= zone.high:
                    key = f"zone:{symbol}:{_zone_id(zone)}:reached:{day}"
                    if self._alert_once(key, msg.zone_alert(report, "reached", zone, price)):
                        sent.append(key)
            level, note = _invalidation(report, price)
            if level is not None:
                key = f"zone:{symbol}:invalidation:{day}"
                text = msg.zone_alert(report, "invalidation", None, price, level, note)
                if self._alert_once(key, text):
                    sent.append(key)
        return sent

    def check_confirmations(self, now: datetime | None = None) -> list[str]:
        """Zone confirmed: a completed daily bar dipped into a support zone and closed above it.

        The zones of the day *before* that bar are used, so the zone existed before the test.
        """
        now = now or datetime.now(UTC)
        if not self.cfg.notify.zone_alerts:
            return []
        sent: list[str] = []
        for inst in self.cfg.tradables:
            daily = self.store.load_prices(inst.symbol, "1d")
            bar = _last_completed_bar(daily, inst.kind, now)
            if bar is None:
                continue
            bar_day = bar.name.date().isoformat()
            payload = self.store.get_zones_before(inst.symbol, bar_day)
            if not payload:
                continue
            report = ZoneReport.model_validate(payload)
            for zone in report.buy_zones:
                if zone.role in SUPPORT_ROLES and bar["low"] <= zone.high < bar["close"]:
                    key = f"zone:{inst.symbol}:{_zone_id(zone)}:confirmed:{bar_day}"
                    text = msg.zone_alert(report, "confirmed", zone, float(bar["close"]))
                    if self._alert_once(key, text):
                        sent.append(key)
        return sent

    # -------------------------------------------------------------- commands
    def handle_command(self, text: str, now: datetime | None = None) -> str:
        """Answer a bot command. Unknown input gets the help text."""
        now = now or datetime.now(UTC)
        parts = text.strip().split()
        command = parts[0].split("@")[0].lower() if parts else ""
        if command == "/heute":
            return msg.events_list(self.cfg, self.todays_events(now), "Termine heute", False)
        if command == "/woche":
            events = [
                e
                for e in self.store.events_between(now, now + timedelta(days=7))
                if e.impact.lower() == "high" or e.kind != "other"
            ]
            return msg.events_list(self.cfg, events, "Termine der nächsten 7 Tage", True)
        if command == "/vix":
            return msg.vix_line(self.store, self.cfg) + msg.FOOTER
        if command == "/status":
            return msg.status(self.cfg, self.store, now, self.telegram.configured, self._ai_ready())
        if command == "/zonen":
            reports = pipeline.load_zone_reports(self.cfg, self.store)
            if len(parts) == 1:
                return msg.zones_overview(reports)
            try:
                symbol = self.cfg.instrument(parts[1]).symbol
            except KeyError:
                return f"Unbekanntes Instrument: {msg.e(parts[1])}"
            if symbol not in reports:
                return f"Für {msg.e(symbol)} gibt es noch keine Zonen."
            return msg.zone_detail(reports[symbol])
        return msg.HELP


def _zone_id(zone: Zone) -> str:
    return f"{zone.role}-{zone.label}".replace(" ", "").replace(".", "").lower()


def _invalidation(report: ZoneReport, price: float) -> tuple[float | None, str]:
    """The broken invalidation level of a report, if any."""
    if report.invalidation and price < report.invalidation:
        return report.invalidation, report.invalidation_note
    plan = report.trade_plan
    if plan and plan.bias == "long" and price < plan.stop_long:
        return plan.stop_long, "Die Long-Lesart ist damit hinfällig."
    if plan and plan.bias == "short" and price > plan.stop_short:
        return plan.stop_short, "Die Short-Lesart ist damit hinfällig."
    return None, ""


def _last_completed_bar(daily, kind: str, now: datetime):
    """The newest daily bar that can no longer change.

    Crypto and FX trade around the clock (bar ends at midnight UTC); exchange
    bars count as final from 22:15 UTC on their own date, after the US close.
    """
    if daily.empty:
        return None
    today = now.astimezone(UTC).date()
    for i in range(len(daily) - 1, max(len(daily) - 4, -1), -1):
        day = daily.index[i].date()
        after_close = (
            kind in ("index", "etf")
            and day == today
            and (
                now.astimezone(UTC).hour,
                now.astimezone(UTC).minute,
            )
            >= (22, 15)
        )
        if day < today or after_close:
            return daily.iloc[i]
    return None
