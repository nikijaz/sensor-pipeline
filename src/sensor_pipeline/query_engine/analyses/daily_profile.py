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
    help="Each stream gets its own row of 24 hourly cells.",
)

UTC_OFFSET_PARAM = ParamSpec(
    name="utc_offset",
    label="UTC offset (hours)",
    control="number",
    default=0,
    minimum=-12,
    maximum=14,
    step=1,
    help="Shift the hour of day into local time, readings are stored in UTC.",
)

STANDARDIZE_PARAM = ParamSpec(
    name="standardize",
    label="Color by deviation from the stream's mean",
    control="checkbox",
    default=True,
    help="Express each hour in standard deviations from the stream's overall mean, so streams with "
    "different units share one color scale.",
)

_SCHEMA = {
    "stream": pl.String,
    "hour": pl.Int64,
    "points": pl.Int64,
    "mean": pl.Float64,
    "median": pl.Float64,
    "sd": pl.Float64,
    "min": pl.Float64,
    "max": pl.Float64,
    "deviation": pl.Float64,
    "z": pl.Float64,
}


def run(
    dataset: pl.DataFrame,
    params: Params,
    catalog: Mapping[str, StreamEntry],
) -> tuple[pl.DataFrame, dict[str, Any] | None]:
    offset = params.integer("utc_offset")
    standardize = params.flag("standardize")
    view = _view(offset, standardize)

    picked = params.streams("streams")
    readings = dataset.filter(pl.col("stream").is_in(picked)).drop_nulls("value")
    if readings.height == 0:
        return pl.DataFrame(schema=_SCHEMA), view

    stream_stats = readings.group_by("stream").agg(
        pl.col("value").mean().alias("stream_mean"),
        pl.col("value").std().alias("stream_sd"),
    )
    table = (
        readings.with_columns(((pl.col("time").dt.hour().cast(pl.Int64) + offset) % 24).alias("hour"))
        .group_by("stream", "hour")
        .agg(
            pl.len().alias("points"),
            pl.col("value").mean().alias("mean"),
            pl.col("value").median().alias("median"),
            pl.col("value").std().alias("sd"),
            pl.col("value").min().alias("min"),
            pl.col("value").max().alias("max"),
        )
        .join(stream_stats, on="stream")
        .with_columns((pl.col("mean") - pl.col("stream_mean")).alias("deviation"))
        .with_columns(
            pl.when(pl.col("stream_sd") > 0).then(pl.col("deviation") / pl.col("stream_sd")).otherwise(0.0).alias("z")
        )
        .sort("stream", "hour")
        .select(pl.col(name).cast(dtype) for name, dtype in _SCHEMA.items())
    )
    return table, view


def _view(offset: int, standardize: bool) -> dict[str, Any]:
    zone = "UTC" if offset == 0 else f"UTC{offset:+d}"
    color: dict[str, Any] = (
        {
            "field": "z",
            "type": "quantitative",
            "title": "SDs from stream mean",
            "scale": {"scheme": "redblue", "reverse": True, "domainMid": 0},
        }
        if standardize
        else {"field": "mean", "type": "quantitative", "title": "Hourly mean", "scale": {"scheme": "viridis"}}
    )
    return {
        "mark": "rect",
        "encoding": {
            "x": {"field": "hour", "type": "ordinal", "title": f"Hour of day ({zone})"},
            "y": {"field": "stream", "type": "nominal", "title": None},
            "color": color,
            "tooltip": [
                {"field": "stream", "type": "nominal"},
                {"field": "hour", "type": "ordinal", "title": "Hour"},
                {"field": "mean", "type": "quantitative", "title": "Mean", "format": ".2f"},
                {"field": "median", "type": "quantitative", "title": "Median", "format": ".2f"},
                {"field": "sd", "type": "quantitative", "title": "SD", "format": ".2f"},
                {"field": "min", "type": "quantitative", "title": "Min", "format": ".2f"},
                {"field": "max", "type": "quantitative", "title": "Max", "format": ".2f"},
                {"field": "z", "type": "quantitative", "title": "SDs from stream mean", "format": "+.2f"},
                {"field": "points", "type": "quantitative", "title": "Readings"},
            ],
        },
        "title": f"Average daily profile by hour ({zone})",
    }


ANALYSIS = Analysis(
    name="daily_profile",
    description="Heatmap of each stream's average reading for every hour of the day.",
    params=(STREAMS_PARAM, UTC_OFFSET_PARAM, STANDARDIZE_PARAM, TIME_RANGE_PARAM),
    run=run,
)
