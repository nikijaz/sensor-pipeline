from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator

TIME_FORMAT = "%Y-%m-%dT%H:%M:%S+00:00"

POINT_COLUMNS: tuple[str, ...] = ("stream", "time", "value")

ErrorCode = Literal[
    "bad_request",
    "bad_params",
    "unknown_query",
    "upstream_error",
    "analysis_error",
    "protocol_error",
    "internal",
    "unreachable",
]


class WireModel(BaseModel):
    """Base for wire models, which reject keys their contract does not declare."""

    model_config = ConfigDict(extra="forbid")


class TableData(WireModel):
    """Columnar table whose rows align with its columns."""

    columns: list[str]
    rows: list[list[Any]]

    @field_validator("rows")
    @classmethod
    def _rows_align_with_columns(cls, rows: list[list[Any]], info: ValidationInfo) -> list[list[Any]]:
        """Reject any row whose length differs from the column list."""
        columns = info.data.get("columns")
        if isinstance(columns, list):
            for index, row in enumerate(rows):
                if len(row) != len(columns):
                    raise ValueError(f"row {index} has {len(row)} values for {len(columns)} columns")
        return rows


class StreamEntry(WireModel):
    """A stream name with its opaque attrs, which no layer interprets."""

    name: str
    attrs: dict[str, str] = Field(default_factory=dict)


class ListStreamsResponse(WireModel):
    """The stream catalog answer served on both sockets."""

    streams: list[StreamEntry]


class ErrorBody(WireModel):
    """A coded error carried by any failed response."""

    code: ErrorCode
    message: str


class ErrorResponse(WireModel):
    """The envelope for a request that cannot be fulfilled."""

    error: ErrorBody


def error_response(code: ErrorCode, message: str) -> ErrorResponse:
    """Build an error envelope."""
    return ErrorResponse(error=ErrorBody(code=code, message=message))


def utc_now() -> datetime:
    """Current time as an aware UTC datetime."""
    return datetime.now(UTC)


def to_wire_time(moment: datetime) -> str:
    """Serialize a datetime to the store's UTC wire format."""
    return moment.astimezone(UTC).strftime(TIME_FORMAT)
