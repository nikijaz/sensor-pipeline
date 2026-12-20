from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import polars as pl

from sensor_pipeline.contracts.common import StreamEntry
from sensor_pipeline.contracts.query import ParamSpec
from sensor_pipeline.query_engine.registry import TIME_RANGE_PARAM, Analysis, ParamError, Params

_LIMIT_PARAM_BY_UNIT = {"C": "temperature_limit", "%": "humidity_limit"}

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

TEMPERATURE_LIMIT_PARAM = ParamSpec(
    name="temperature_limit",
    label="Temperature limit (C)",
    control="number",
    default=0.0,
    step=0.5,
    help="Forecast when Celsius streams reach this value.",
)

HUMIDITY_LIMIT_PARAM = ParamSpec(
    name="humidity_limit",
    label="Humidity limit (%)",
    control="number",
    default=90.0,
    minimum=0.0,
    maximum=100.0,
    step=1.0,
    help="Forecast when percent humidity streams reach this value.",
)

MAX_FORECAST_PARAM = ParamSpec(
    name="max_forecast_minutes",
    label="Max forecast time (minutes)",
    control="number",
    default=1440,
    minimum=10,
    maximum=10080,
    step=10,
    help="How far into the future to look for the limit. If the line reaches it later than this, no time is given.",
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
    "limit": pl.Float64,
    "minutes_to_limit": pl.Float64,
    "outlook": pl.String,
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
    horizon = params.number("max_forecast_minutes")
    limits = {unit: params.number(name) for unit, name in _LIMIT_PARAM_BY_UNIT.items()}
    view = _view(window)

    readings = dataset.drop_nulls("value")
    if readings.height == 0:
        return pl.DataFrame(schema=_SCHEMA), view

    present = readings.get_column("stream").unique().to_list()
    units = {name: catalog[name].attrs.get("unit", "") if name in catalog else "" for name in present}

    latest = pl.col("time").max().over("stream")
    recent = readings.filter(pl.col("time") >= latest - pl.duration(minutes=window)).with_columns(
        ((pl.col("time") - latest).dt.total_seconds() / 60.0).alias("t")
    )
    fits = _fit_lines(recent, units, limits, horizon)

    ahead = pl.coalesce("minutes_to_limit", pl.lit(float(window)))
    forecast = fits.filter(pl.col("slope_per_min").is_not_null()).select(
        "stream",
        (pl.col("last_time") + pl.duration(seconds=(ahead * 60).round().cast(pl.Int64))).alias("time"),
        pl.lit(None, dtype=pl.Float64).alias("value"),
        ahead.alias("t"),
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
            "limit",
            pl.col("minutes_to_limit").round(1),
            "outlook",
        )
    )
    return table, view


def _fit_lines(
    recent: pl.DataFrame,
    units: Mapping[str, str],
    limits: Mapping[str, float],
    horizon: float,
) -> pl.DataFrame:
    """One row per stream: the least-squares line through its readings and the forecast from it."""
    t, v = pl.col("t"), pl.col("value")
    slope = pl.col("slope_per_min")
    minutes = pl.col("raw_minutes")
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
            pl.col("stream").replace_strict(units, default="", return_dtype=pl.String).alias("unit"),
        )
        .with_columns(
            (pl.col("v_mean") - slope * pl.col("t_mean")).alias("fitted_now"),
            pl.col("unit").replace_strict(limits, default=None, return_dtype=pl.Float64).alias("limit"),
            pl.when(slope > 0)
            .then(pl.lit("rising"))
            .when(slope < 0)
            .then(pl.lit("falling"))
            .when(slope == 0)
            .then(pl.lit("flat"))
            .otherwise(pl.lit("unknown"))
            .alias("trend"),
        )
        .with_columns(pl.when(slope != 0).then((pl.col("limit") - pl.col("fitted_now")) / slope).alias("raw_minutes"))
        .with_columns(
            pl.when(pl.col("limit").is_null())
            .then(pl.lit("no limit for this unit"))
            .when(slope.is_null())
            .then(pl.lit("not enough readings"))
            .when(slope == 0)
            .then(pl.lit("flat, never reaches the limit"))
            .when(minutes <= 0)
            .then(pl.lit("moving away from the limit"))
            .when(minutes > horizon)
            .then(pl.lit(f"not within the next {horizon:g} min"))
            .otherwise(pl.lit("reaches the limit"))
            .alias("outlook"),
            pl.when((minutes > 0) & (minutes <= horizon)).then(minutes).alias("minutes_to_limit"),
        )
        .select(
            "stream",
            "last_time",
            "current_value",
            "slope_per_min",
            "r2",
            "fitted_now",
            "limit",
            "trend",
            "minutes_to_limit",
            "outlook",
        )
    )


def _view(window: int) -> dict[str, Any]:
    return {
        "mark": "line",
        "transform": [{"fold": ["value", "fitted", "limit"], "as": ["line", "reading"]}],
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
                "scale": {"domain": ["value", "fitted", "limit"], "range": ["#4c78a8", "#e45756", "#9e9e9e"]},
                "legend": {
                    "labelExpr": "{value: 'readings', fitted: 'fitted trend and forecast', limit: 'limit'}[datum.label]"
                },
            },
            "strokeDash": {
                "field": "line",
                "type": "nominal",
                "scale": {"domain": ["value", "fitted", "limit"], "range": [[1, 0], [6, 4], [2, 2]]},
                "legend": None,
            },
            "tooltip": [
                {"field": "stream", "type": "nominal"},
                {"field": "time", "type": "temporal", "title": "Time", "format": "%Y-%m-%d %H:%M"},
                {"field": "value", "type": "quantitative", "title": "Reading"},
                {"field": "fitted", "type": "quantitative", "title": "Fitted"},
                {"field": "slope_per_min", "type": "quantitative", "title": "Slope per minute"},
                {"field": "r2", "type": "quantitative", "title": "R2"},
                {"field": "minutes_to_limit", "type": "quantitative", "title": "Minutes to limit"},
                {"field": "outlook", "type": "nominal", "title": "Outlook"},
            ],
        },
        "resolve": {"scale": {"x": "independent", "y": "independent"}},
        "width": 560,
        "height": 130,
        "title": f"Readings over the last {window} min and the fitted trend projected ahead",
    }


ANALYSIS = Analysis(
    name="trend_forecast",
    description="Fits a line through each stream's recent readings: slope per minute, R2, and minutes until a limit.",
    params=(
        STREAMS_PARAM,
        WINDOW_PARAM,
        TEMPERATURE_LIMIT_PARAM,
        HUMIDITY_LIMIT_PARAM,
        MAX_FORECAST_PARAM,
        TIME_RANGE_PARAM,
    ),
    run=run,
)
