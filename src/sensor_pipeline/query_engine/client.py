from __future__ import annotations

from datetime import datetime
from typing import Any

import polars as pl
from pydantic import BaseModel

from sensor_pipeline.contracts import ingest, settings, transport
from sensor_pipeline.contracts.common import (
    POINT_COLUMNS,
    ErrorCode,
    ErrorResponse,
    ListStreamsResponse,
    StreamEntry,
)

_FRAME_SCHEMA = {"stream": pl.String, "time": pl.String, "value": pl.Float64}


class ClientError(RuntimeError):
    """The ingest layer could not serve this request."""

    def __init__(self, code: ErrorCode, message: str) -> None:
        """Record the wire code alongside the message."""
        super().__init__(message)
        self.code: ErrorCode = code
        self.message = message


def _call(command: BaseModel) -> ingest.IngestReply:
    """Send one command and return its validated reply."""
    try:
        reply = transport.exchange(settings.ingest_socket_path(), command, ingest.parse_reply, "ingest")
    except transport.RpcError as exc:
        raise ClientError(exc.code, exc.message) from exc
    if isinstance(reply, ErrorResponse):
        raise ClientError(reply.error.code, f"{reply.error.code}: {reply.error.message}")
    return reply


def fetch_points(since: datetime | None, until: datetime | None) -> pl.DataFrame:
    """Fetch the stored points as a typed Polars frame."""
    reply = _call(ingest.FetchCommand(command="fetch", params=ingest.FetchParams(since=since, until=until)))
    if not isinstance(reply, ingest.FetchResponse):
        raise ClientError("protocol_error", f"expected a points payload, got {type(reply).__name__}")
    table = reply.points
    if tuple(table.columns) != POINT_COLUMNS:
        raise ClientError("protocol_error", f"expected columns {list(POINT_COLUMNS)}, got {table.columns}")

    by_column: dict[str, list[Any]] = {name: [] for name in table.columns}
    for row in table.rows:
        for name, cell in zip(table.columns, row, strict=True):
            by_column[name].append(cell)
    frame = pl.DataFrame(by_column, schema=_FRAME_SCHEMA)
    return frame.with_columns(pl.col("time").str.to_datetime(time_zone="UTC"))


def list_streams() -> list[StreamEntry]:
    """Fetch the stream catalog the ingest layer registered."""
    reply = _call(ingest.ListStreamsCommand(command="list_streams"))
    if not isinstance(reply, ListStreamsResponse):
        raise ClientError("protocol_error", f"expected a stream catalog, got {type(reply).__name__}")
    return reply.streams
