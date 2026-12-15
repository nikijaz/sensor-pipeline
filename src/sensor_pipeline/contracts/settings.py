from __future__ import annotations

import os
from pathlib import Path

_DEFAULT_DIR = Path("data")


def _env_path(name: str, default: str) -> Path:
    """Read a path from the environment, falling back to the data directory."""
    raw = os.environ.get(name)
    return Path(raw) if raw else _DEFAULT_DIR / default


def db_path() -> Path:
    """The SQLite database the ingest process owns."""
    return _env_path("INGEST_DB", "readings.db")


def ingest_socket_path() -> Path:
    """The socket served by `uv run ingest`."""
    return _env_path("INGEST_SOCKET", "ingest.sock")


def query_socket_path() -> Path:
    """The socket served by `uv run query`."""
    return _env_path("QUERY_SOCKET", "query.sock")
