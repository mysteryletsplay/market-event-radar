"""``radar serve``: APScheduler jobs plus Telegram long polling in one process."""

from __future__ import annotations

import logging
import signal
import threading
from collections.abc import Callable

from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.interval import IntervalTrigger

from ..config import Config
from .service import RadarService
from .telegram import TelegramClient, TelegramError

log = logging.getLogger(__name__)


def _guard(name: str, func: Callable[[], object]) -> Callable[[], None]:
    """A failing job is logged and tried again at its next run."""

    def run() -> None:
        try:
            func()
        except Exception:
            log.exception("job %s failed", name)

    return run


def _clock(value: str) -> tuple[int, int]:
    hour, minute = value.split(":")
    return int(hour), int(minute)


def build_scheduler(cfg: Config, service: RadarService) -> BackgroundScheduler:
    """All times are wall-clock times in the configured zone (default Europe/Berlin)."""
    scheduler = BackgroundScheduler(
        timezone=cfg.timezone,
        job_defaults={"coalesce": True, "max_instances": 1, "misfire_grace_time": 600},
    )
    tz = cfg.timezone
    scheduler.add_job(
        _guard("events", service.job_events), IntervalTrigger(minutes=1, timezone=tz), id="events"
    )
    scheduler.add_job(
        _guard("update", service.job_update),
        IntervalTrigger(minutes=cfg.schedule.update_minutes, timezone=tz),
        id="update",
    )
    scheduler.add_job(
        _guard("zone_alerts", service.job_zone_alerts),
        IntervalTrigger(minutes=cfg.notify.zone_check_minutes, timezone=tz),
        id="zone_alerts",
    )
    hour, minute = _clock(cfg.notify.morning_brief)
    scheduler.add_job(
        _guard("morning", service.job_morning),
        CronTrigger(hour=hour, minute=minute, timezone=tz),
        id="morning",
    )
    hour, minute = _clock(cfg.schedule.daily_recalc)
    scheduler.add_job(
        _guard("daily", service.job_update),
        CronTrigger(hour=hour, minute=minute, timezone=tz),
        id="daily",
    )
    return scheduler


def poll_commands(
    telegram: TelegramClient, service: RadarService, stop: threading.Event, poll_seconds: int = 25
) -> None:
    """Answer commands from the configured chat until ``stop`` is set."""
    offset: int | None = None
    while not stop.is_set():
        try:
            updates = telegram.get_updates(offset, poll_seconds)
        except TelegramError as exc:
            log.warning("Telegram polling failed: %s", exc)
            stop.wait(15)
            continue
        for update in updates:
            offset = int(update["update_id"]) + 1
            text = ((update.get("message") or {}).get("text") or "").strip()
            if not text.startswith("/"):
                continue
            if not telegram.is_authorised(update):
                log.warning("ignored a command from an unknown chat")
                continue
            try:
                service.send(service.handle_command(text))
            except Exception:
                log.exception("command %s failed", text.split()[0])


def serve(cfg: Config, service: RadarService, telegram: TelegramClient) -> None:
    """Run until SIGINT/SIGTERM."""
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    service.heartbeat()
    scheduler = build_scheduler(cfg, service)
    scheduler.start()
    # First refresh right away so that the dashboard and zones exist.
    threading.Thread(target=_guard("initial update", service.job_update), daemon=True).start()
    log.info("radar service started (timezone %s)", cfg.timezone)
    if telegram.configured:
        poller = threading.Thread(target=poll_commands, args=(telegram, service, stop), daemon=True)
        poller.start()
    else:
        log.warning("Telegram is not configured: no messages, no commands")
    stop.wait()
    log.info("shutting down")
    scheduler.shutdown(wait=False)
