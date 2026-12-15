from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import Field, TypeAdapter, field_validator

from sensor_pipeline.contracts.common import ErrorResponse, ListStreamsResponse, TableData, WireModel


def _as_utc(value: datetime) -> datetime:
    """Treat a naive datetime as UTC."""
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value


class FetchParams(WireModel):
    """Inclusive UTC bounds, where None means unbounded."""

    since: datetime | None = None
    until: datetime | None = None

    @field_validator("since", "until")
    @classmethod
    def _normalize(cls, value: datetime | None) -> datetime | None:
        """Reject or relocate naive timestamps."""
        return _as_utc(value) if value is not None else None


class EmptyParams(WireModel):
    """A command payload carrying no settings."""


class FetchCommand(WireModel):
    """Ask for the stored points inside a time window."""

    command: Literal["fetch"]
    params: FetchParams = Field(default_factory=FetchParams)


class ListStreamsCommand(WireModel):
    """Ask for the streams the store knows about."""

    command: Literal["list_streams"]
    params: EmptyParams = Field(default_factory=EmptyParams)


class FetchResponse(WireModel):
    """The columnar payload of raw points."""

    points: TableData


IngestReply = FetchResponse | ListStreamsResponse | ErrorResponse

_COMMAND_ADAPTER = TypeAdapter(FetchCommand | ListStreamsCommand)
_REPLY_ADAPTER = TypeAdapter(IngestReply)


def parse_command(message: dict[str, Any]) -> FetchCommand | ListStreamsCommand:
    """Validate a raw request into one of this protocol's commands."""
    return _COMMAND_ADAPTER.validate_python(message)


def parse_reply(message: dict[str, Any]) -> IngestReply:
    """Validate an ingest answer into one of this protocol's replies."""
    return _REPLY_ADAPTER.validate_python(message)
