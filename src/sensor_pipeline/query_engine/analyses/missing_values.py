from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import polars as pl

from sensor_pipeline.contracts.common import StreamEntry
from sensor_pipeline.contracts.query import ParamSpec
from sensor_pipeline.query_engine.registry import TIME_RANGE_PARAM, Analysis, Params

STREAMS_PARAM = ParamSpec(
    name="streams",
    label="Streams",
    control="multiselect",
    options_source="streams",
    help="Pick streams to check for missing values.",
)

_STEP_MINUTES = 1

_SCHEMA = {"stream": pl.String, "total": pl.Int64, "missing": pl.Int64, "share": pl.Float64}


def run(
    dataset: pl.DataFrame,
    params: Params,
    catalog: Mapping[str, StreamEntry],
) -> tuple[pl.DataFrame, dict[str, Any] | None]:
    picked = params.streams("streams")

    if dataset.height == 0:
        return pl.DataFrame(schema=_SCHEMA), _view()

    filtered = dataset.filter(pl.col("stream").is_in(picked))
    if filtered.height == 0:
        return pl.DataFrame(schema=_SCHEMA), _view()

    table = (
        filtered.group_by("stream")
        .agg(
            pl.len().cast(pl.Int64).alias("present"),
            pl.col("value").null_count().cast(pl.Int64).alias("nulls"),
            pl.col("time").min().alias("first"),
            pl.col("time").max().alias("last"),
        )
        .with_columns(
            (((pl.col("last") - pl.col("first")).dt.total_minutes() // _STEP_MINUTES) + 1)
            .cast(pl.Int64)
            .alias("total")
        )
        .with_columns(
            (pl.col("total") - pl.col("present") + pl.col("nulls")).clip(lower_bound=0).alias("missing")
        )
        .with_columns((pl.col("missing") / pl.col("total")).cast(pl.Float64).alias("share"))
        .sort("stream")
        .select(*_SCHEMA)
    )
    return table, _view()


def _view() -> dict[str, Any]:
    return {
        "mark": "bar",
        "encoding": {
            "x": {"field": "stream", "type": "nominal", "title": "Stream"},
            "y": {"field": "missing", "type": "quantitative", "title": "Missing readings"},
            "tooltip": [
                {"field": "stream", "type": "nominal"},
                {"field": "missing", "type": "quantitative"},
                {"field": "total", "type": "quantitative"},
                {"field": "share", "type": "quantitative", "format": {"precision": 3}},
            ],
        },
        "title": "Missing readings per stream",
    }


ANALYSIS = Analysis(
    name="missing_values",
    description="Missing readings per stream, counting gaps and null values.",
    params=(STREAMS_PARAM, TIME_RANGE_PARAM),
    run=run,
)
