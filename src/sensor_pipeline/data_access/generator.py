from __future__ import annotations

import json
import logging
import math
import random
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

from sensor_pipeline.contracts.common import to_wire_time, utc_now
from sensor_pipeline.data_access import store, validator

logger = logging.getLogger(__name__)

_HISTORY_DAYS = 7
_STEP = timedelta(minutes=1)

_MIN_DROP_RATE = 0.01
_MAX_DROP_RATE = 0.025


def _random_drop_rate() -> float:
    """A drop rate drawn once per stream, when the program launches."""
    return random.uniform(_MIN_DROP_RATE, _MAX_DROP_RATE)


@dataclass(frozen=True)
class StreamSpec:
    """A stream the generator accumulates, plus the attrs it gets tagged with."""

    name: str
    kind: str
    attrs: dict[str, str] = field(default_factory=dict)
    drop_rate: float = field(default_factory=_random_drop_rate)


STREAMS: tuple[StreamSpec, ...] = (
    StreamSpec(
        "station-01.temperature",
        "temperature",
        {"metric": "temperature", "station": "station-01", "unit": "C"},
    ),
    StreamSpec(
        "station-02.temperature",
        "temperature",
        {"metric": "temperature", "station": "station-02", "unit": "C"},
    ),
    StreamSpec(
        "station-01.humidity",
        "humidity",
        {"metric": "humidity", "station": "station-01", "unit": "%"},
    ),
    StreamSpec(
        "station-02.humidity",
        "humidity",
        {"metric": "humidity", "station": "station-02", "unit": "%"},
    ),
)


def catalog_entries() -> list[tuple[str, str]]:
    """Store-shaped (name, attrs_json) pairs for every generated stream."""
    return [(spec.name, json.dumps(spec.attrs, sort_keys=True)) for spec in STREAMS]


_MINUTES_PER_DAY = 1440


def _diurnal(minutes: int) -> float:
    """Daily shape in [-1, 1], peaking near 14:00 UTC."""
    phase = 2 * math.pi * (minutes - 14 * 60) / _MINUTES_PER_DAY
    return math.cos(phase)


def _sample(kind: str, when: datetime, rng: random.Random) -> float:
    """One reading of a given kind at a given instant."""
    minutes = when.hour * 60 + when.minute
    day_index = datetime(when.year, when.month, when.day, tzinfo=UTC).toordinal()
    weather = math.sin(2 * math.pi * day_index / 5.0)
    daily = _diurnal(minutes)
    if kind == "temperature":
        value = 2.0 + 3.0 * weather + 3.5 * daily + rng.gauss(0.0, 0.6)
        return round(value, 2)
    if kind == "humidity":
        value = 78.0 - 10.0 * daily - 6.0 * weather + rng.gauss(0.0, 3.0)
        return round(min(98.0, max(35.0, value)), 2)
    raise ValueError(f"unknown stream kind: {kind}")


def _floor_minute(when: datetime) -> datetime:
    """Round a time down to its whole minute."""
    return when.replace(second=0, microsecond=0)


def _batch_at(moment: datetime, rng: random.Random) -> list[store.Point]:
    """Sample every stream at one moment, dropping some points at random or on validation."""
    stamp = to_wire_time(moment)
    batch: list[store.Point] = []
    for spec in STREAMS:
        value = _sample(spec.kind, moment, rng)
        if rng.random() < spec.drop_rate:
            continue
        try:
            validator.validate(spec.name, moment, value)
        except validator.InvalidPoint as exc:
            logger.warning("dropped generated point %s@%s: %s", spec.name, stamp, exc)
            continue
        batch.append(store.Point(spec.name, stamp, value))
    return batch


def ensure_history(db_path: Path) -> None:
    """Backfill the last week at one-minute spacing if the store is empty."""
    if store.first_time(db_path) is not None:
        logger.info("store already has data, skipping backfill")
        return
    rng = random.Random()
    end = _floor_minute(utc_now())
    start = end - timedelta(days=_HISTORY_DAYS)
    points: list[store.Point] = []
    dropped = 0
    current = start
    while current <= end:
        batch = _batch_at(current, rng)
        dropped += len(STREAMS) - len(batch)
        points.extend(batch)
        current += _STEP
    inserted = store.append_batch(db_path, points)
    logger.info("backfilled %d points (%d dropped)", inserted, dropped)


def _next_boundary(now: datetime) -> datetime:
    """The next whole minute strictly after a time."""
    return _floor_minute(now) + timedelta(minutes=1)


def accumulate_forever(db_path: Path, stop: Callable[[], bool] | None = None) -> None:
    """Append one point per stream at every minute boundary, until stopped."""
    rng = random.Random()
    logger.info("generator: waiting for the next minute boundary...")
    while not (stop and stop()):
        target = _next_boundary(utc_now())
        sleep_for = (target - utc_now()).total_seconds()
        if sleep_for > 0:
            time.sleep(sleep_for + 0.2)
        current = _floor_minute(utc_now())
        batch = _batch_at(current, rng)
        inserted = store.append_batch(db_path, batch)
        logger.info("appended %d live points at %s", inserted, to_wire_time(current))
