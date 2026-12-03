from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

from market_radar.config import Config, load_config
from market_radar.data.store import Store

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).parent / "fixtures"


def load_prices(name: str) -> pd.DataFrame:
    """Load a saved daily price fixture, e.g. ``btc_eur`` (real Yahoo data)."""
    frame = pd.read_csv(FIXTURES / f"{name}_1d.csv", index_col="date", parse_dates=True)
    frame.index = pd.DatetimeIndex(frame.index, tz="UTC", name="ts")
    frame["volume"] = 0.0
    return frame


def load_json(name: str):
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def btc() -> pd.DataFrame:
    return load_prices("btc_eur")


@pytest.fixture(scope="session")
def gspc() -> pd.DataFrame:
    return load_prices("gspc")


@pytest.fixture(scope="session")
def gdaxi() -> pd.DataFrame:
    return load_prices("gdaxi")


@pytest.fixture(scope="session")
def vix() -> pd.DataFrame:
    return load_prices("vix")


@pytest.fixture(scope="session")
def eurusd() -> pd.DataFrame:
    return load_prices("eurusd")


@pytest.fixture()
def cfg(tmp_path) -> Config:
    for name in ("config.yaml", "events.yaml", "event_history.yaml"):
        shutil.copy(ROOT / name, tmp_path / name)
    return load_config(tmp_path / "config.yaml")


@pytest.fixture()
def store(cfg) -> Store:
    s = Store(cfg.db_path)
    yield s
    s.close()


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    """Fail loudly if a test tries to open a real network connection."""
    import socket

    def guard(*args, **kwargs):
        raise RuntimeError("network access is not allowed in tests")

    monkeypatch.setattr(socket.socket, "connect", guard)
