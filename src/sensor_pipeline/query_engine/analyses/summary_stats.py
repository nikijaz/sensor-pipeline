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
    help="Pick streams for summary statistics.",
)

_SCHEMA = {
    "stream": pl.String,
    "min": pl.Float64,
    "max": pl.Float64,
    "mean": pl.Float64,
}


def run(
    dataset: pl.DataFrame,
    params: Params,
    catalog: Mapping[str, StreamEntry],
) -> tuple[pl.DataFrame, dict[str, Any] | None]:
    picked = params.streams("streams")

    if dataset.height == 0:
        return pl.DataFrame(schema=_SCHEMA), _view()

    table = (
        dataset.filter(pl.col("stream").is_in(picked))
        .drop_nulls("value")
        .group_by("stream")
        .agg(
            pl.col("value").min().cast(pl.Float64).alias("min"),
            pl.col("value").max().cast(pl.Float64).alias("max"),
            pl.col("value").mean().cast(pl.Float64).alias("mean"),
        )
        .sort("stream")
    )
    return table, _view()


def _view() -> dict[str, Any]:
    return {
        "mark": "bar",
        "encoding": {
            "x": {"field": "stream", "type": "nominal", "title": "Stream"},
            "y": {"field": "mean", "type": "quantitative", "title": "Mean value"},
            "tooltip": [
                {"field": "stream", "type": "nominal"},
                {"field": "min", "type": "quantitative"},
                {"field": "max", "type": "quantitative"},
                {"field": "mean", "type": "quantitative"},
            ],
        },
        "title": "Summary stats per stream",
    }


ANALYSIS = Analysis(
    name="summary_stats",
    description="Min, max and mean for each stream.",
    params=(STREAMS_PARAM, TIME_RANGE_PARAM),
    run=run,
)
