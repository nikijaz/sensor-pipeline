from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import polars as pl

from sensor_pipeline.contracts.common import StreamEntry
from sensor_pipeline.contracts.query import ParamSpec
from sensor_pipeline.query_engine.registry import TIME_RANGE_PARAM, Analysis, ParamError, Params

_MAGNUS_A = 17.62
_MAGNUS_B = 243.12

_RISK_LEVELS = ["high", "medium", "low"]
_RISK_COLORS = ["#d62728", "#ff9f1c", "#2e8b57"]

TEMPERATURE_PARAM = ParamSpec(
    name="temperature",
    label="Temperature streams",
    control="multiselect",
    options_source="streams",
    options_filter={"metric": "temperature", "unit": "C"},
    help="Each one is paired with the humidity stream of the same station.",
)

HUMIDITY_PARAM = ParamSpec(
    name="humidity",
    label="Humidity streams",
    control="multiselect",
    options_source="streams",
    options_filter={"metric": "humidity", "unit": "%"},
    help="Each one is paired with the temperature stream of the same station.",
)

INTERVAL_PARAM = ParamSpec(
    name="interval",
    label="Average over (minutes)",
    control="number",
    default=60,
    minimum=1,
    maximum=1440,
    step=1,
    help="Readings are averaged into buckets of this size before the spread is computed.",
)

THRESHOLD_PARAM = ParamSpec(
    name="threshold",
    label="Risk threshold (C)",
    control="number",
    default=2.0,
    minimum=0.5,
    maximum=10.0,
    step=0.5,
    help="A spread below this is medium risk, below half of it is high risk.",
)

_SCHEMA = {
    "station": pl.String,
    "time": pl.String,
    "temperature": pl.Float64,
    "humidity": pl.Float64,
    "dew_point": pl.Float64,
    "spread": pl.Float64,
    "risk": pl.String,
}


def run(
    dataset: pl.DataFrame,
    params: Params,
    catalog: Mapping[str, StreamEntry],
) -> tuple[pl.DataFrame, dict[str, Any] | None]:
    interval = params.integer("interval")
    threshold = params.number("threshold")
    view = _view(threshold)

    readings = dataset.drop_nulls("value")
    if readings.height == 0:
        return pl.DataFrame(schema=_SCHEMA), view

    every = f"{interval}m"
    temps = _per_station(readings, catalog, "temperature", every)
    hums = _per_station(readings, catalog, "humidity", every)
    paired = temps.join(hums, on=["station", "bucket"], how="inner")
    if paired.height == 0:
        raise ParamError("no station has both a temperature and a humidity stream selected")

    table = (
        paired.filter(pl.col("humidity") > 0)
        .with_columns(pl.col("humidity").clip(upper_bound=100.0))
        .with_columns(_dew_point(pl.col("temperature"), pl.col("humidity")).alias("dew_point"))
        .with_columns((pl.col("temperature") - pl.col("dew_point")).alias("spread"))
        .with_columns(
            pl.when(pl.col("spread") < threshold / 2)
            .then(pl.lit("high"))
            .when(pl.col("spread") < threshold)
            .then(pl.lit("medium"))
            .otherwise(pl.lit("low"))
            .alias("risk")
        )
        .sort("station", "bucket")
        .select(
            "station",
            pl.col("bucket").dt.strftime("%Y-%m-%dT%H:%M:%SZ").alias("time"),
            pl.col("temperature").round(2),
            pl.col("humidity").round(2),
            pl.col("dew_point").round(2),
            pl.col("spread").round(2),
            "risk",
        )
    )
    return table, view


def _per_station(readings: pl.DataFrame, catalog: Mapping[str, StreamEntry], metric: str, every: str) -> pl.DataFrame:
    """Average one metric per station and time bucket, using the streams' station and metric tags."""
    stations = {
        name: entry.attrs["station"]
        for name, entry in catalog.items()
        if entry.attrs.get("metric") == metric and "station" in entry.attrs
    }
    return (
        readings.filter(pl.col("stream").is_in(list(stations)))
        .with_columns(
            pl.col("stream").replace_strict(stations, return_dtype=pl.String).alias("station"),
            pl.col("time").dt.truncate(every).alias("bucket"),
        )
        .group_by("station", "bucket")
        .agg(pl.col("value").mean().alias(metric))
    )


def _dew_point(temperature: pl.Expr, humidity: pl.Expr) -> pl.Expr:
    gamma = (humidity / 100.0).log() + _MAGNUS_A * temperature / (_MAGNUS_B + temperature)
    return _MAGNUS_B * gamma / (_MAGNUS_A - gamma)


def _view(threshold: float) -> dict[str, Any]:
    return {
        "mark": "circle",
        "encoding": {
            "x": {
                "field": "time",
                "type": "temporal",
                "title": "Time (UTC)",
                "scale": {"type": "utc"},
                "axis": {"format": "%a %d", "tickCount": "day"},
            },
            "y": {"field": "spread", "type": "quantitative", "title": "Spread (C)"},
            "color": {
                "field": "risk",
                "type": "nominal",
                "title": "Condensation risk",
                "scale": {"domain": _RISK_LEVELS, "range": _RISK_COLORS},
            },
            "row": {"field": "station", "type": "nominal", "title": None},
            "tooltip": [
                {"field": "station", "type": "nominal"},
                {"field": "time", "type": "temporal", "title": "Time", "format": "%Y-%m-%d %H:%M"},
                {"field": "temperature", "type": "quantitative", "title": "Temperature (C)"},
                {"field": "humidity", "type": "quantitative", "title": "Humidity (%)"},
                {"field": "dew_point", "type": "quantitative", "title": "Dew point (C)"},
                {"field": "spread", "type": "quantitative", "title": "Spread (C)"},
                {"field": "risk", "type": "nominal", "title": "Risk"},
            ],
        },
        "width": 560,
        "height": 140,
        "title": f"Condensation risk: spread below {threshold:g} C is medium, below {threshold / 2:g} C is high",
    }


ANALYSIS = Analysis(
    name="condensation_risk",
    description="How close each station's air is to condensing: temperature minus dew point, labeled high, medium or low.",
    params=(TEMPERATURE_PARAM, HUMIDITY_PARAM, INTERVAL_PARAM, THRESHOLD_PARAM, TIME_RANGE_PARAM),
    run=run,
)
