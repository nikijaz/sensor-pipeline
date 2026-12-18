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
    help="Streams to summarise.",
)

_SCHEMA = {
    "stream": pl.String,
    "points": pl.Int64,
    "min": pl.Float64,
    "max": pl.Float64,
    "mean": pl.Float64,
    "median": pl.Float64,
    "sd": pl.Float64,
}


def run(
    dataset: pl.DataFrame,
    params: Params,
    catalog: Mapping[str, StreamEntry],
) -> tuple[pl.DataFrame, dict[str, Any] | None]:
    picked = params.streams("streams")
    selected = dataset.filter(pl.col("stream").is_in(picked))
    if selected.height == 0:
        return pl.DataFrame(schema=_SCHEMA), None

    table = (
        selected.drop_nulls("value")
        .group_by("stream")
        .agg(
            pl.len().cast(pl.Int64).alias("points"),
            pl.col("value").min().cast(pl.Float64).alias("min"),
            pl.col("value").max().cast(pl.Float64).alias("max"),
            pl.col("value").mean().cast(pl.Float64).alias("mean"),
            pl.col("value").median().cast(pl.Float64).alias("median"),
            pl.col("value").std().cast(pl.Float64).alias("sd"),
        )
        .sort("stream")
        .select(*_SCHEMA)
    )
    return table, None


ANALYSIS = Analysis(
    name="summary_stats",
    description="Min, max, mean, median and standard deviation per stream.",
    params=(STREAMS_PARAM, TIME_RANGE_PARAM),
    run=run,
)
