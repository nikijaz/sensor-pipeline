from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import polars as pl

from sensor_pipeline.contracts.common import StreamEntry
from sensor_pipeline.contracts.query import ParamSpec
from sensor_pipeline.query_engine.registry import TIME_RANGE_PARAM, Analysis, ParamError, Params

_MIN_R2 = 0.1

STREAMS_PARAM = ParamSpec(
    name="streams",
    label="Streams",
    control="multiselect",
    options_source="streams",
    help="Each stream gets its own fitted line and forecast.",
)

WINDOW_PARAM = ParamSpec(
    name="window_minutes",
    label="Trend window (minutes)",
    control="number",
    default=60,
    minimum=5,
    maximum=1440,
    step=5,
    help="The line is fitted through each stream's readings from this many minutes before its latest one.",
)

FORECAST_AHEAD_PARAM = ParamSpec(
    name="forecast_minutes",
    label="Forecast ahead (minutes)",
    control="number",
    default=60,
    minimum=5,
    maximum=1440,
    step=5,
    help="How far past the latest reading the fitted line is projected.",
)

_SCHEMA = {
    "stream": pl.String,
    "time": pl.String,
    "value": pl.Float64,
    "fitted": pl.Float64,
    "trend": pl.String,
    "slope_per_min": pl.Float64,
    "r2": pl.Float64,
    "current_value": pl.Float64,
    "forecast_value": pl.Float64,
}

_TIME_FORMAT = "%Y-%m-%dT%H:%M:%SZ"


def run(
    dataset: pl.DataFrame,
    params: Params,
    catalog: Mapping[str, StreamEntry],
) -> tuple[pl.DataFrame, dict[str, Any] | None]:
    if not params.streams("streams"):
        raise ParamError("param 'streams': pick at least one stream")
    window = params.integer("window_minutes")
    ahead = params.integer("forecast_minutes")
    view = _view(window, ahead)

    readings = dataset.drop_nulls("value")
    if readings.height == 0:
        return pl.DataFrame(schema=_SCHEMA), view

    latest = pl.col("time").max().over("stream")
    recent = readings.filter(pl.col("time") >= latest - pl.duration(minutes=window)).with_columns(
        ((pl.col("time") - latest).dt.total_seconds() / 60.0).alias("t")
    )
    fits = _fit_lines(recent, ahead)

    forecast = fits.filter(pl.col("slope_per_min").is_not_null()).select(
        "stream",
        (pl.col("last_time") + pl.duration(minutes=ahead)).alias("time"),
        pl.lit(None, dtype=pl.Float64).alias("value"),
        pl.lit(float(ahead)).alias("t"),
    )
    points = pl.concat([recent.select("stream", "time", "value", "t"), forecast])

    table = (
        points.join(fits, on="stream", how="left")
        .with_columns((pl.col("fitted_now") + pl.col("slope_per_min") * pl.col("t")).alias("fitted"))
        .sort("stream", "time")
        .select(
            "stream",
            pl.col("time").dt.strftime(_TIME_FORMAT),
            pl.col("value").round(2),
            pl.col("fitted").round(2),
            "trend",
            pl.col("slope_per_min").round(4),
            pl.col("r2").round(3),
            pl.col("current_value").round(2),
            pl.col("forecast_value").round(2),
        )
    )
    return table, view


def _fit_lines(recent: pl.DataFrame, ahead: int) -> pl.DataFrame:
    """One row per stream: the least-squares line through its readings and where it is in `ahead` minutes."""
    t, v = pl.col("t"), pl.col("value")
    slope = pl.col("slope_per_min")
    return (
        recent.group_by("stream")
        .agg(
            pl.col("time").max().alias("last_time"),
            v.sort_by("time").last().alias("current_value"),
            t.mean().alias("t_mean"),
            v.mean().alias("v_mean"),
            ((t - t.mean()) * (v - v.mean())).sum().alias("sxy"),
            (t - t.mean()).pow(2).sum().alias("sxx"),
            (v - v.mean()).pow(2).sum().alias("syy"),
        )
        .with_columns(
            pl.when(pl.col("sxx") > 0).then(pl.col("sxy") / pl.col("sxx")).alias("slope_per_min"),
            pl.when((pl.col("sxx") > 0) & (pl.col("syy") > 0))
            .then(pl.col("sxy").pow(2) / (pl.col("sxx") * pl.col("syy")))
            .alias("r2"),
        )
        .with_columns((pl.col("v_mean") - slope * pl.col("t_mean")).alias("fitted_now"))
        .with_columns(
            (pl.col("fitted_now") + slope * ahead).alias("forecast_value"),
            pl.when(slope.is_null())
            .then(pl.lit("not enough readings"))
            .when(pl.col("r2").is_null() | (pl.col("r2") < _MIN_R2))
            .then(pl.lit("no clear trend"))
            .when(slope > 0)
            .then(pl.lit("rising"))
            .otherwise(pl.lit("falling"))
            .alias("trend"),
        )
        .select("stream", "last_time", "current_value", "slope_per_min", "r2", "fitted_now", "forecast_value", "trend")
    )


def _view(window: int, ahead: int) -> dict[str, Any]:
    return {
        "mark": "line",
        "transform": [{"fold": ["value", "fitted"], "as": ["line", "reading"]}],
        "encoding": {
            "x": {
                "field": "time",
                "type": "temporal",
                "title": "Time (UTC)",
                "scale": {"type": "utc"},
                "axis": {"format": "%H:%M"},
            },
            "y": {"field": "reading", "type": "quantitative", "title": None, "scale": {"zero": False}},
            "row": {"field": "stream", "type": "nominal", "title": None},
            "color": {
                "field": "line",
                "type": "nominal",
                "title": None,
                "scale": {"domain": ["value", "fitted"], "range": ["#4c78a8", "#e45756"]},
                "legend": {"labelExpr": "datum.label == 'fitted' ? 'fitted trend and forecast' : 'readings'"},
            },
            "strokeDash": {
                "field": "line",
                "type": "nominal",
                "scale": {"domain": ["value", "fitted"], "range": [[1, 0], [6, 4]]},
                "legend": None,
            },
            "tooltip": [
                {"field": "stream", "type": "nominal"},
                {"field": "time", "type": "temporal", "title": "Time", "format": "%Y-%m-%d %H:%M"},
                {"field": "value", "type": "quantitative", "title": "Reading"},
                {"field": "fitted", "type": "quantitative", "title": "Fitted"},
                {"field": "trend", "type": "nominal", "title": "Trend"},
                {"field": "slope_per_min", "type": "quantitative", "title": "Slope per minute"},
                {"field": "r2", "type": "quantitative", "title": "R2"},
                {"field": "forecast_value", "type": "quantitative", "title": f"In {ahead} min"},
            ],
        },
        "resolve": {"scale": {"x": "independent", "y": "independent"}},
        "width": 560,
        "height": 130,
        "title": f"Readings over the last {window} min and the trend {ahead} min ahead",
    }


ANALYSIS = Analysis(
    name="trend_forecast",
    description="Fits a line through each stream's recent readings: slope per minute, R2, and where it is heading.",
    params=(STREAMS_PARAM, WINDOW_PARAM, FORECAST_AHEAD_PARAM, TIME_RANGE_PARAM),
    run=run,
)
