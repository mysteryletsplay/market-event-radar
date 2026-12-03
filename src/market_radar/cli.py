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
def update(config: Path | None = ConfigOption) -> None:
    """Fetch prices and calendar events and store them in SQLite."""
    from . import pipeline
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
    store.close()


def main() -> None:  # pragma: no cover
    app()


if __name__ == "__main__":  # pragma: no cover
    main()
