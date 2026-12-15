from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta

_FUTURE_TOLERANCE = timedelta(minutes=5)


class InvalidPoint(ValueError):
    """A generated point failed the validity check."""


def validate(stream: str, when: datetime, value: float) -> None:
    """Raise InvalidPoint describing the first rule a point breaks."""
    if not stream:
        raise InvalidPoint("empty stream name")
    if when.tzinfo is None:
        raise InvalidPoint("timestamp is not timezone-aware")
    if not math.isfinite(value):
        raise InvalidPoint("value is not finite")
    if when > datetime.now(UTC) + _FUTURE_TOLERANCE:
        raise InvalidPoint("timestamp is in the future")
