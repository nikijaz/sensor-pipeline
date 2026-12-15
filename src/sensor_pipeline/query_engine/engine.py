from __future__ import annotations

from datetime import UTC, date, datetime, time

import polars as pl
from pydantic import ValidationError

from sensor_pipeline.contracts.common import ErrorCode, StreamEntry, TableData
from sensor_pipeline.contracts.query import (
    ParamSpec,
    QueryCommand,
    QueryResponse,
    ViewSpec,
    allowed_streams,
)
from sensor_pipeline.query_engine import client, registry
from sensor_pipeline.query_engine.analyses import REGISTRY
from sensor_pipeline.query_engine.registry import Params


class EngineError(RuntimeError):
    """A query failed, carrying the wire code it will be answered with."""

    def __init__(self, code: ErrorCode, message: str) -> None:
        """Record the code alongside the message."""
        super().__init__(message)
        self.code: ErrorCode = code
        self.message = message


def _as_utc_start(day: date | None) -> datetime | None:
    """The first instant of a UTC day."""
    return datetime.combine(day, time.min, tzinfo=UTC) if day else None


def _as_utc_end(day: date | None) -> datetime | None:
    """The last instant of a UTC day."""
    return datetime.combine(day, time.max, tzinfo=UTC) if day else None


def _time_bounds(specs: tuple[ParamSpec, ...], params: Params) -> tuple[datetime | None, datetime | None]:
    """The fetch window the analysis's timerange param selects."""
    for spec in specs:
        if spec.control == "timerange":
            value = params.time_range(spec.name)
            if value is not None:
                return _as_utc_start(value.since), _as_utc_end(value.until)
    return None, None


def _resolve_stream_params(
    specs: tuple[ParamSpec, ...],
    params: Params,
    catalog: dict[str, StreamEntry],
) -> list[str] | None:
    """The streams to narrow to, or None when no picker constrains the dataset."""
    wanted: set[str] = set()
    constrained = False
    for spec in specs:
        if spec.options_source != "streams":
            continue
        names = registry.picker_selections(spec, params)
        if not names and spec.options_filter:
            names = allowed_streams(spec, catalog.values())
        constrained = constrained or bool(spec.options_filter)
        for name in names:
            entry = catalog.get(name)
            if entry is None:
                raise registry.ParamError(f"param '{spec.name}': unknown stream '{name}'")
            if not spec.accepts(entry):
                raise registry.ParamError(
                    f"param '{spec.name}': stream '{name}' fails the declared attrs filter {spec.options_filter}"
                )
            wanted.add(name)
    if wanted:
        return sorted(wanted)
    return [] if constrained else None


def run_query(command: QueryCommand) -> QueryResponse:
    """Run one analysis and return its contract response."""
    analysis = REGISTRY.get(command.query)
    if analysis is None:
        raise EngineError("unknown_query", f"no analysis named '{command.query}'")

    try:
        params = registry.validate_params(analysis.params, command.params)
    except registry.ParamError as exc:
        raise EngineError("bad_params", str(exc)) from exc

    try:
        catalog = {entry.name: entry for entry in client.list_streams()}
    except client.ClientError as exc:
        raise EngineError("upstream_error", f"ingest layer: {exc.message}") from exc

    try:
        streams = _resolve_stream_params(analysis.params, params, catalog)
    except registry.ParamError as exc:
        raise EngineError("bad_params", str(exc)) from exc

    since, until = _time_bounds(analysis.params, params)
    try:
        dataset = client.fetch_points(since, until)
    except client.ClientError as exc:
        raise EngineError("upstream_error", f"ingest layer: {exc.message}") from exc

    if streams is not None and dataset.height:
        dataset = dataset.filter(pl.col("stream").is_in(streams))

    try:
        table, view = analysis.run(dataset, params, catalog)
    except registry.ParamError as exc:
        raise EngineError("bad_params", str(exc)) from exc
    except Exception as exc:
        raise EngineError("analysis_error", f"'{analysis.name}' failed: {exc}") from exc

    try:
        return QueryResponse(
            query=analysis.name,
            data=_table_to_payload(table),
            view=ViewSpec(grammar="vega-lite", spec=view) if view is not None else None,
        )
    except ValidationError as exc:
        raise EngineError("internal", f"analysis produced an invalid response: {exc}") from exc


def _table_to_payload(table: pl.DataFrame) -> TableData:
    """Turn a result frame into the contract's columnar table."""
    return TableData(columns=list(table.columns), rows=[list(row) for row in table.iter_rows()])
