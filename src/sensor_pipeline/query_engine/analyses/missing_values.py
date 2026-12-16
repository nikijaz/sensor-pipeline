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

_SCHEMA = {"stream": pl.String, "missing": pl.Int64, "total": pl.Int64, "share": pl.Float64}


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
        .group_by("stream")
        .agg(
            pl.len().cast(pl.Int64).alias("total"),
            pl.col("value").null_count().cast(pl.Int64).alias("missing"),
        )
        .with_columns((pl.col("missing") / pl.col("total")).cast(pl.Float64).alias("share"))
        .sort("stream")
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
        "title": "Missing values per stream",
    }


ANALYSIS = Analysis(
    name="missing_values",
    description="Counts missing/null readings for each stream.",
    params=(STREAMS_PARAM, TIME_RANGE_PARAM),
    run=run,
)
