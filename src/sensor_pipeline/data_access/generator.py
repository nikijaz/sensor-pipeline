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


_SPIKE_RATE = 0.001
_EPISODE_START_RATE = 1 / (2 * _MINUTES_PER_DAY)
_EPISODE_MINUTES = (5, 20)
_ANOMALY_SIZE: dict[str, tuple[float, float]] = {"temperature": (8.0, 15.0), "humidity": (25.0, 40.0)}
_HUMIDITY_BOUNDS = (0.0, 100.0)


@dataclass
class Anomalies:
    """Injects spikes and short level shifts, so outlier analyses have something to find.

    A spike moves one reading, an episode, like a window left open, shifts every reading of one
    stream for a few minutes. Both are a few times the spread of the normal signal.
    """

    remaining: dict[str, int] = field(default_factory=dict)
    offset: dict[str, float] = field(default_factory=dict)
    injected: int = 0

    def apply(self, spec: StreamSpec, value: float, rng: random.Random) -> float:
        """The reading with any spike or ongoing episode added."""
        low, high = _ANOMALY_SIZE[spec.kind]
        if self.remaining.get(spec.name, 0) > 0:
            self.remaining[spec.name] -= 1
            shifted = value + self.offset[spec.name]
        elif rng.random() < _EPISODE_START_RATE:
            self.remaining[spec.name] = rng.randint(*_EPISODE_MINUTES) - 1
            self.offset[spec.name] = rng.choice((-1.0, 1.0)) * rng.uniform(low, high)
            shifted = value + self.offset[spec.name]
        elif rng.random() < _SPIKE_RATE:
            shifted = value + rng.choice((-1.0, 1.0)) * rng.uniform(low, high)
        else:
            return value
        self.injected += 1
        if spec.kind == "humidity":
            shifted = min(_HUMIDITY_BOUNDS[1], max(_HUMIDITY_BOUNDS[0], shifted))
        return round(shifted, 2)


def _floor_minute(when: datetime) -> datetime:
    """Round a time down to its whole minute."""
    return when.replace(second=0, microsecond=0)


def _batch_at(moment: datetime, rng: random.Random, anomalies: Anomalies) -> list[store.Point]:
    """Sample every stream at one moment, injecting anomalies and dropping some points at random or on validation."""
    stamp = to_wire_time(moment)
    batch: list[store.Point] = []
    for spec in STREAMS:
        value = anomalies.apply(spec, _sample(spec.kind, moment, rng), rng)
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
    anomalies = Anomalies()
    end = _floor_minute(utc_now())
    start = end - timedelta(days=_HISTORY_DAYS)
    points: list[store.Point] = []
    dropped = 0
    current = start
    while current <= end:
        batch = _batch_at(current, rng, anomalies)
        dropped += len(STREAMS) - len(batch)
        points.extend(batch)
        current += _STEP
    inserted = store.append_batch(db_path, points)
    logger.info("backfilled %d points (%d dropped, %d anomalous)", inserted, dropped, anomalies.injected)


def _next_boundary(now: datetime) -> datetime:
    """The next whole minute strictly after a time."""
    return _floor_minute(now) + timedelta(minutes=1)


def accumulate_forever(db_path: Path, stop: Callable[[], bool] | None = None) -> None:
    """Append one point per stream at every minute boundary, until stopped."""
    rng = random.Random()
    anomalies = Anomalies()
    logger.info("generator: waiting for the next minute boundary...")
    while not (stop and stop()):
        target = _next_boundary(utc_now())
        sleep_for = (target - utc_now()).total_seconds()
        if sleep_for > 0:
            time.sleep(sleep_for + 0.2)
        current = _floor_minute(utc_now())
        batch = _batch_at(current, rng, anomalies)
        inserted = store.append_batch(db_path, batch)
        logger.info("appended %d live points at %s", inserted, to_wire_time(current))
