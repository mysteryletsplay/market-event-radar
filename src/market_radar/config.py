"""Configuration loading (config.yaml) and secrets (.env)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field, model_validator

Kind = Literal["index", "etf", "fx", "vol", "crypto"]

_KIND_FALLBACK = {
    "zigzag_daily_pct": 6.0,
    "zigzag_weekly_pct": 12.0,
    "zone_tolerance_pct": 1.0,
    "history": "10y",
}


class Instrument(BaseModel):
    symbol: str
    name: str
    kind: Kind
    region: str | None = None  # "eu" | "us" | "fx"; used for Fed next-day logic
    source_symbol: str | None = None  # Yahoo symbol if different from ``symbol``
    divide_by: str | None = None  # divide the source series by this symbol's close
    zigzag_daily_pct: float | None = None
    zigzag_weekly_pct: float | None = None
    zone_tolerance_pct: float | None = None
    history: str | None = None

    @property
    def yahoo_symbol(self) -> str:
        return self.source_symbol or self.symbol

    @property
    def is_crypto(self) -> bool:
        return self.kind == "crypto"

    @property
    def tradable(self) -> bool:
        """Instruments that get Elliott/zone analysis (not the VIX)."""
        return self.kind != "vol"


class CalendarConfig(BaseModel):
    forex_factory_url: str = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"
    currencies: list[str] = ["USD", "EUR"]
    impacts: list[str] = ["High"]


class BacktestConfig(BaseModel):
    lookback_years: int = 2


class AIConfig(BaseModel):
    enabled: bool = True
    model: str = "claude-opus-5-5"
    max_tokens: int = 16000
    effort: str | None = None  # low | medium | high | xhigh | max; None = model default
    use_web_search: bool = True
    web_search_tool: str = "web_search_20260209"
    web_search_max_uses: int = 4
    price_per_web_search: float = 0.01
    refusal_fallback: bool = True  # let the API re-run a declined request on a fallback model
    daily_cost_limit_usd: float = 1.0
    price_input_per_mtok: float = 4.0
    price_output_per_mtok: float = 20.0
    probability_tolerance: float = 3.0
    max_retries: int = 2


class NotifyConfig(BaseModel):
    reminder_minutes_before: int = 60
    followup_minutes_after: int = 90
    morning_brief: str = "07:30"
    zone_alerts: bool = True
    zone_check_minutes: int = 15
    near_zone_pct: float = 3.0


class ScheduleConfig(BaseModel):
    update_minutes: int = 30
    daily_recalc: str = "23:30"


class ManualZone(BaseModel):
    symbol: str
    low: float
    high: float
    side: Literal["buy", "target", "resistance", "support"] = "buy"
    note: str = ""


class Config(BaseModel):
    timezone: str = "Europe/Berlin"
    database: str = "data/radar.db"
    site_dir: str = "site"
    events_file: str = "events.yaml"
    base_currency: Literal["EUR", "USD"] = "EUR"
    defaults: dict[str, dict] = Field(default_factory=dict)
    instruments: list[Instrument]
    vix_symbol: str = "^VIX"
    fx_symbol: str = "EURUSD=X"
    btc_symbol: str = "BTC-EUR"
    positions: dict[str, float] = Field(default_factory=dict)
    manual_zones: list[ManualZone] = Field(default_factory=list)
    calendar: CalendarConfig = Field(default_factory=CalendarConfig)
    backtest: BacktestConfig = Field(default_factory=BacktestConfig)
    ai: AIConfig = Field(default_factory=AIConfig)
    notify: NotifyConfig = Field(default_factory=NotifyConfig)
    schedule: ScheduleConfig = Field(default_factory=ScheduleConfig)
    base_dir: Path = Path(".")

    @model_validator(mode="after")
    def _apply_defaults(self) -> Config:
        for inst in self.instruments:
            kind_defaults = self.defaults.get(inst.kind, {})
            for key, fallback in _KIND_FALLBACK.items():
                if getattr(inst, key) is None:
                    setattr(inst, key, kind_defaults.get(key, fallback))
        symbols = [i.symbol for i in self.instruments]
        if len(symbols) != len(set(symbols)):
            raise ValueError("duplicate instrument symbols in config")
        return self

    def instrument(self, symbol: str) -> Instrument:
        wanted = symbol.upper()
        for inst in self.instruments:
            if inst.symbol.upper() == wanted or inst.symbol.upper().lstrip("^") == wanted:
                return inst
        # Convenience: "BTC" -> "BTC-EUR"
        for inst in self.instruments:
            if inst.symbol.upper().split("-")[0] == wanted:
                return inst
        raise KeyError(f"unknown instrument: {symbol}")

    def path(self, value: str) -> Path:
        p = Path(value)
        return p if p.is_absolute() else self.base_dir / p

    @property
    def db_path(self) -> Path:
        return self.path(self.database)

    @property
    def events_path(self) -> Path:
        return self.path(self.events_file)

    @property
    def site_path(self) -> Path:
        return self.path(self.site_dir)

    @property
    def tradables(self) -> list[Instrument]:
        return [i for i in self.instruments if i.tradable]

    @property
    def cryptos(self) -> list[Instrument]:
        return [i for i in self.instruments if i.is_crypto]


class Secrets(BaseModel):
    anthropic_api_key: str | None = None
    telegram_bot_token: str | None = None
    telegram_chat_id: str | None = None

    def __repr__(self) -> str:  # never print secret values
        flags = {k: bool(v) for k, v in self.model_dump().items()}
        return f"Secrets({flags})"

    __str__ = __repr__


def load_config(path: str | Path | None = None) -> Config:
    """Load config.yaml; relative paths inside it resolve against its folder."""
    cfg_path = Path(path or os.environ.get("RADAR_CONFIG") or "config.yaml")
    if not cfg_path.exists():
        raise FileNotFoundError(f"config file not found: {cfg_path}")
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    raw["base_dir"] = cfg_path.resolve().parent
    return Config.model_validate(raw)


def load_secrets(base_dir: Path | None = None) -> Secrets:
    """Read secrets from the environment (after loading .env if present)."""
    env_file = (base_dir or Path(".")) / ".env"
    if env_file.exists():
        load_dotenv(env_file)

    def get(name: str) -> str | None:
        value = (os.environ.get(name) or "").strip()
        return None if not value or value.startswith("your-") else value

    return Secrets(
        anthropic_api_key=get("ANTHROPIC_API_KEY"),
        telegram_bot_token=get("TELEGRAM_BOT_TOKEN"),
        telegram_chat_id=get("TELEGRAM_CHAT_ID"),
    )
