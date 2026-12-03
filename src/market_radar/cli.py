"""Command line interface: ``radar <command>``."""

from __future__ import annotations

from pathlib import Path

import typer

from . import DISCLAIMER_EN, __version__
from .config import Config, load_config, load_secrets
from .logging_setup import setup_logging

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="market-event-radar: macro events meet market context. " + DISCLAIMER_EN,
)

ConfigOption = typer.Option(None, "--config", "-c", help="Path to config.yaml")


def _load(config: Path | None) -> Config:
    setup_logging()
    try:
        return load_config(config)
    except FileNotFoundError as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(2) from exc


@app.command()
def version() -> None:
    """Print the version."""
    typer.echo(__version__)


@app.command()
def status(config: Path | None = ConfigOption) -> None:
    """Show configuration and which secrets are set (never their values)."""
    cfg = _load(config)
    secrets = load_secrets(cfg.base_dir)
    typer.echo(f"market-event-radar {__version__}")
    typer.echo(f"config dir : {cfg.base_dir}")
    typer.echo(f"database   : {cfg.db_path} ({'exists' if cfg.db_path.exists() else 'missing'})")
    typer.echo(f"instruments: {len(cfg.instruments)}")
    typer.echo(f"AI model   : {cfg.ai.model} (enabled={cfg.ai.enabled})")
    typer.echo(f"Anthropic key : {'set' if secrets.anthropic_api_key else 'missing'}")
    typer.echo(f"Telegram token: {'set' if secrets.telegram_bot_token else 'missing'}")
    typer.echo(f"Telegram chat : {'set' if secrets.telegram_chat_id else 'missing'}")
    typer.echo(DISCLAIMER_EN)


@app.command()
def update(
    ai: bool = typer.Option(True, help="Also generate AI scenarios for upcoming events"),
    config: Path | None = ConfigOption,
) -> None:
    """Fetch prices and events, recompute zones and (optionally) AI scenarios."""
    from . import pipeline
    from .ai.scenarios import ScenarioService
    from .data.store import Store

    cfg = _load(config)
    store = Store(cfg.db_path)
    result = pipeline.update_data(cfg, store)
    for status in result["calendar"]:
        state = f"ok ({status.count} events)" if status.ok else f"FAILED: {status.error}"
        typer.echo(f"calendar {status.name}: {state}")
    errors = result["price_errors"]
    typer.echo(f"prices: {len(cfg.instruments) - len(errors)}/{len(cfg.instruments)} ok")
    for symbol, error in errors.items():
        typer.secho(f"  {symbol}: {error}", fg=typer.colors.YELLOW)
    typer.echo(f"zones: {result['zones']} instruments analysed")
    if ai and cfg.ai.enabled:
        service = ScenarioService(cfg, store, load_secrets(cfg.base_dir))
        status = pipeline.generate_scenarios(cfg, store, service)
        typer.echo(
            f"AI scenarios: {len(status['generated'])} new, {len(status['cached'])} cached, "
            f"cost today ${status['cost_today_usd']:.2f}"
        )
        for key, error in status["errors"].items():
            typer.secho(f"  {key}: {error}", fg=typer.colors.YELLOW)
    store.close()


@app.command()
def dashboard(
    refresh: bool = typer.Option(False, help="Run `radar update` first"),
    config: Path | None = ConfigOption,
) -> None:
    """Render the static dashboard to site/index.html."""
    from . import pipeline
    from .dashboard.render import render_dashboard
    from .data.store import Store

    cfg = _load(config)
    store = Store(cfg.db_path)
    if refresh:
        pipeline.update_data(cfg, store)
    elif not pipeline.load_zone_reports(cfg, store):
        pipeline.compute_zones(cfg, store)
    target = render_dashboard(cfg, store)
    typer.echo(f"dashboard written to {target}")
    store.close()


@app.command()
def zones(
    symbol: str = typer.Argument(..., help="Instrument, e.g. BTC-EUR, BTC or GDAXI"),
    intraday: bool = typer.Option(False, help="Also analyse the 1h chart (fetches data)"),
    refresh: bool = typer.Option(False, help="Fetch fresh daily prices first"),
    config: Path | None = ConfigOption,
) -> None:
    """Print Elliott/Fibonacci zones of one instrument as text."""
    from .analysis.zones import analyze_instrument, format_report
    from .data import prices as px
    from .data.store import Store

    cfg = _load(config)
    try:
        inst = cfg.instrument(symbol)
    except KeyError as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(2) from exc
    store = Store(cfg.db_path)
    daily = store.load_prices(inst.symbol, "1d")
    if refresh or daily.empty:
        daily = px.load_instrument(cfg, inst, "1d")
        store.save_prices(inst.symbol, "1d", daily)
        for extra in {cfg.fx_symbol, cfg.btc_symbol} - {inst.symbol}:
            if store.load_prices(extra, "1d").empty or refresh:
                store.save_prices(extra, "1d", px.load_instrument(cfg, cfg.instrument(extra)))
    hourly = px.load_instrument(cfg, inst, "1h", range_="60d") if intraday else None
    report = analyze_instrument(
        cfg,
        inst,
        daily,
        fx=store.load_prices(cfg.fx_symbol, "1d"),
        btc=store.load_prices(cfg.btc_symbol, "1d"),
        intraday=hourly,
    )
    typer.echo(format_report(report))
    store.close()


@app.command()
def backtest(
    event: str = typer.Option(..., "--event", "-e", help="fomc | ecb | nfp | us_cpi | ez_cpi"),
    force: bool = typer.Option(False, help="Ignore the cached result of today"),
    config: Path | None = ConfigOption,
) -> None:
    """Historical reaction of all instruments on past event days."""
    from .analysis.backtest import format_backtest, run_backtest
    from .data.store import Store

    cfg = _load(config)
    store = Store(cfg.db_path)
    try:
        result = run_backtest(cfg, store, event.lower().replace("-", "_"), force=force)
    except ValueError as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(2) from exc
    if not any(row.n for row in result.rows):
        typer.secho("No price data yet - run `radar update` first.", fg=typer.colors.YELLOW)
    typer.echo(format_backtest(result))
    store.close()


def _service(cfg: Config):
    from .ai.scenarios import ScenarioService
    from .data.store import Store
    from .notify.service import RadarService
    from .notify.telegram import TelegramClient

    secrets = load_secrets(cfg.base_dir)
    store = Store(cfg.db_path)
    telegram = TelegramClient(secrets.telegram_bot_token, secrets.telegram_chat_id)
    scenarios = ScenarioService(cfg, store, secrets) if secrets.anthropic_api_key else None
    return RadarService(cfg, store, telegram, scenarios), telegram, store


@app.command("notify-test")
def notify_test(config: Path | None = ConfigOption) -> None:
    """Send a test message to the configured Telegram chat."""
    from . import DISCLAIMER_DE
    from .notify.telegram import TelegramError

    cfg = _load(config)
    _, telegram, store = _service(cfg)
    try:
        telegram.send(f"✅ <b>Market Event Radar</b>: Testnachricht.\n<i>{DISCLAIMER_DE}</i>")
    except TelegramError as exc:
        typer.secho(f"Telegram test failed: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from exc
    finally:
        store.close()
    typer.echo("test message sent")


@app.command()
def serve(config: Path | None = ConfigOption) -> None:
    """Run the scheduler and the Telegram bot until stopped (Ctrl+C / SIGTERM)."""
    from .notify.scheduler import serve as run

    cfg = _load(config)
    service, telegram, store = _service(cfg)
    typer.echo(DISCLAIMER_EN)
    try:
        run(cfg, service, telegram)
    finally:
        store.close()


@app.command()
def health(
    max_age: int = typer.Option(300, help="Maximum heartbeat age in seconds"),
    config: Path | None = ConfigOption,
) -> None:
    """Exit 0 if `radar serve` wrote a heartbeat recently (for Docker/systemd checks)."""
    from datetime import UTC, datetime

    from .data.store import Store

    cfg = _load(config)
    if not cfg.db_path.exists():
        typer.echo("unhealthy: no database")
        raise typer.Exit(1)
    store = Store(cfg.db_path)
    beat = store.get_meta("heartbeat")
    store.close()
    age = (datetime.now(UTC) - datetime.fromisoformat(beat)).total_seconds() if beat else None
    if age is None or age > max_age:
        typer.echo(f"unhealthy: last heartbeat {'never' if age is None else f'{age:.0f}s ago'}")
        raise typer.Exit(1)
    typer.echo(f"healthy: heartbeat {age:.0f}s ago")


def main() -> None:  # pragma: no cover
    app()


if __name__ == "__main__":  # pragma: no cover
    main()
