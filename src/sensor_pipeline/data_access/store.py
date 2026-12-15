from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

from sensor_pipeline.contracts.common import POINT_COLUMNS, TableData, to_wire_time


class Point(NamedTuple):
    """One stored reading in wire form: stream name, UTC time string, value."""

    stream: str
    time: str
    value: float


def _connect(path: Path) -> sqlite3.Connection:
    """Open the database with WAL enabled, creating its folder."""
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=30)
    connection.execute("PRAGMA journal_mode=WAL")
    return connection


def init_db(path: Path) -> None:
    """Create the points and streams tables if missing."""
    with _connect(path) as connection:
        connection.execute(
            "CREATE TABLE IF NOT EXISTS points ("
            "  stream TEXT NOT NULL,"
            "  time   TEXT NOT NULL,"
            "  value  REAL NOT NULL,"
            "  PRIMARY KEY (stream, time)"
            ") WITHOUT ROWID"
        )
        connection.execute("CREATE INDEX IF NOT EXISTS points_time ON points (time)")
        connection.execute(
            "CREATE TABLE IF NOT EXISTS streams (  name  TEXT PRIMARY KEY,  attrs TEXT NOT NULL DEFAULT '{}')"
        )


def register_streams(path: Path, entries: Sequence[tuple[str, str]]) -> None:
    """Record stream names and attrs, leaving known ones untouched."""
    if not entries:
        return
    with _connect(path) as connection:
        connection.executemany("INSERT OR IGNORE INTO streams (name, attrs) VALUES (?, ?)", list(entries))


def stream_catalog(path: Path) -> list[tuple[str, str]]:
    """Every registered stream as (name, attrs_json), sorted by name."""
    with _connect(path) as connection:
        rows = connection.execute("SELECT name, attrs FROM streams ORDER BY name")
    return [(str(row[0]), str(row[1])) for row in rows]


def append_batch(path: Path, points: Sequence[Point]) -> int:
    """Insert points, skipping duplicates, and return how many were added."""
    if not points:
        return 0
    with _connect(path) as connection:
        cursor = connection.executemany(
            "INSERT OR IGNORE INTO points (stream, time, value) VALUES (?, ?, ?)",
            list(points),
        )
        return cursor.rowcount


def fetch(path: Path, since: datetime | None, until: datetime | None) -> TableData:
    """Read the points inside an inclusive UTC window."""
    query = "SELECT stream, time, value FROM points"
    conditions: list[str] = []
    arguments: list[str] = []
    if since is not None:
        conditions.append("time >= ?")
        arguments.append(to_wire_time(since))
    if until is not None:
        conditions.append("time <= ?")
        arguments.append(to_wire_time(until))
    if conditions:
        query += " WHERE " + " AND ".join(conditions)
    query += " ORDER BY time, stream"
    with _connect(path) as connection:
        rows = [list(row) for row in connection.execute(query, arguments)]
    return TableData(columns=list(POINT_COLUMNS), rows=rows)


def first_time(path: Path) -> str | None:
    """Timestamp of the oldest point, or None for an empty store."""
    with _connect(path) as connection:
        row = connection.execute("SELECT MIN(time) FROM points").fetchone()
    return str(row[0]) if row is not None and row[0] is not None else None
