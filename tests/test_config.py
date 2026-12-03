from pathlib import Path

from typer.testing import CliRunner

from market_radar.cli import app
from market_radar.config import load_config, load_secrets
from market_radar.logging_setup import mask_secrets

ROOT = Path(__file__).resolve().parents[1]


def test_repo_config_loads():
    cfg = load_config(ROOT / "config.yaml")
    assert cfg.timezone == "Europe/Berlin"
    symbols = {i.symbol for i in cfg.instruments}
    assert {"^GDAXI", "^GSPC", "^VIX", "BTC-EUR", "SUI-EUR"} <= symbols


def test_kind_defaults_applied():
    cfg = load_config(ROOT / "config.yaml")
    btc = cfg.instrument("BTC-EUR")
    assert btc.zigzag_daily_pct == 20 and btc.history == "max"
    dax = cfg.instrument("GDAXI")
    assert dax.zigzag_daily_pct == 6 and dax.zone_tolerance_pct == 1.0
    sui = cfg.instrument("sui")
    assert sui.yahoo_symbol == "SUI20947-USD" and sui.divide_by == "EURUSD=X"


def test_secrets_ignore_placeholders_and_hide_values(monkeypatch, tmp_path):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "your-anthropic-api-key")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "12345:abcdefSECRET")
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)
    secrets = load_secrets(tmp_path)
    assert secrets.anthropic_api_key is None
    assert secrets.telegram_bot_token == "12345:abcdefSECRET"
    assert "SECRET" not in repr(secrets)


def test_mask_secrets(monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "12345:abcdefSECRET")
    text = mask_secrets("GET https://api.telegram.org/bot12345:abcdefSECRET/sendMessage")
    assert "SECRET" not in text and "/bot***" in text


def test_cli_status():
    result = CliRunner().invoke(app, ["status", "--config", str(ROOT / "config.yaml")])
    assert result.exit_code == 0
    assert "Not financial advice" in result.output
