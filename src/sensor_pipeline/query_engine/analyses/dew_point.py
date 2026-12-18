from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import polars as pl

from sensor_pipeline.contracts.common import StreamEntry
from sensor_pipeline.contracts.query import ParamSpec
from sensor_pipeline.query_engine.registry import TIME_RANGE_PARAM, Analysis, ParamError, Params

_MAGNUS_A = 17.62
_MAGNUS_B = 243.12

_COMFORT_LEVELS = ["dry", "comfortable", "humid"]
_COMFORT_COLORS = ["#d4a017", "#2e8b57", "#1f77b4"]

TEMPERATURE_PARAM = ParamSpec(
    name="temperature",
    label="Temperature stream",
    control="select",
    options_source="streams",
    options_filter={"metric": "temperature", "unit": "C"},
    help="Air temperature in Celsius.",
)

HUMIDITY_PARAM = ParamSpec(
    name="humidity",
    label="Humidity stream",
    control="select",
    options_source="streams",
    options_filter={"metric": "humidity", "unit": "%"},
    help="Relative humidity in percent, measured in the same place as the temperature.",
)

INTERVAL_PARAM = ParamSpec(
    name="interval",
    label="Average over (minutes)",
    control="number",
    default=60,
    minimum=1,
    maximum=1440,
    step=1,
    help="Both streams are averaged into buckets of this size before they are combined.",
)

DRY_BELOW_PARAM = ParamSpec(
    name="dry_below",
    label="Dry below (dew point, C)",
    control="number",
    default=10.0,
    step=0.5,
    help="A dew point under this value feels dry.",
)

HUMID_ABOVE_PARAM = ParamSpec(
    name="humid_above",
    label="Humid above (dew point, C)",
    control="number",
    default=16.0,
    step=0.5,
    help="A dew point over this value feels humid or muggy.",
)

_SCHEMA = {
    "time": pl.String,
    "temperature": pl.Float64,
    "humidity": pl.Float64,
    "dew_point": pl.Float64,
    "spread": pl.Float64,
    "comfort": pl.String,
}


def run(
    dataset: pl.DataFrame,
    params: Params,
    catalog: Mapping[str, StreamEntry],
) -> tuple[pl.DataFrame, dict[str, Any] | None]:
    temperature = params.stream("temperature")
    humidity = params.stream("humidity")
    interval = params.integer("interval")
    dry_below = params.number("dry_below")
    humid_above = params.number("humid_above")
    if dry_below > humid_above:
        raise ParamError(f"'dry below' ({dry_below:g}) must not be greater than 'humid above' ({humid_above:g})")

    every = f"{interval}m"
    temps = _bucketed(dataset, temperature, every, "temperature")
    hums = _bucketed(dataset, humidity, every, "humidity")
    view = _view(temperature, humidity)
    if temps.height == 0 or hums.height == 0:
        return pl.DataFrame(schema=_SCHEMA), view

    table = (
        temps.join(hums, on="bucket", how="inner")
        .filter(pl.col("humidity") > 0)
        .with_columns(pl.col("humidity").clip(upper_bound=100.0))
        .with_columns(_dew_point(pl.col("temperature"), pl.col("humidity")).alias("dew_point"))
        .with_columns(
            (pl.col("temperature") - pl.col("dew_point")).alias("spread"),
            pl.when(pl.col("dew_point") < dry_below)
            .then(pl.lit("dry"))
            .when(pl.col("dew_point") > humid_above)
            .then(pl.lit("humid"))
            .otherwise(pl.lit("comfortable"))
            .alias("comfort"),
        )
        .sort("bucket")
        .select(
            pl.col("bucket").dt.strftime("%Y-%m-%dT%H:%M:%SZ").alias("time"),
            pl.col("temperature").round(2),
            pl.col("humidity").round(2),
            pl.col("dew_point").round(2),
            pl.col("spread").round(2),
            pl.col("comfort"),
        )
    )
    return table, view


def _bucketed(dataset: pl.DataFrame, stream: str, every: str, column: str) -> pl.DataFrame:
    return (
        dataset.filter(pl.col("stream") == stream)
        .drop_nulls("value")
        .with_columns(pl.col("time").dt.truncate(every).alias("bucket"))
        .group_by("bucket")
        .agg(pl.col("value").mean().alias(column))
    )


def _dew_point(temperature: pl.Expr, humidity: pl.Expr) -> pl.Expr:
    gamma = (humidity / 100.0).log() + _MAGNUS_A * temperature / (_MAGNUS_B + temperature)
    return _MAGNUS_B * gamma / (_MAGNUS_A - gamma)


def _view(temperature: str, humidity: str) -> dict[str, Any]:
    return {
        "mark": "circle",
        "encoding": {
            "x": {"field": "time", "type": "temporal", "title": "Time (UTC)", "scale": {"type": "utc"}},
            "y": {"field": "dew_point", "type": "quantitative", "title": "Dew point (C)"},
            "color": {
                "field": "comfort",
                "type": "nominal",
                "title": "Comfort",
                "scale": {"domain": _COMFORT_LEVELS, "range": _COMFORT_COLORS},
            },
            "tooltip": [
                {"field": "time", "type": "temporal", "title": "Time", "format": "%Y-%m-%d %H:%M"},
                {"field": "temperature", "type": "quantitative", "title": "Temperature (C)"},
                {"field": "humidity", "type": "quantitative", "title": "Humidity (%)"},
                {"field": "dew_point", "type": "quantitative", "title": "Dew point (C)"},
                {"field": "spread", "type": "quantitative", "title": "Spread (C)"},
                {"field": "comfort", "type": "nominal", "title": "Comfort"},
            ],
        },
        "title": f"Dew point from {temperature} and {humidity}",
    }


ANALYSIS = Analysis(
    name="dew_point",
    description="Dew point from a temperature and a humidity stream, labeled dry, comfortable or humid.",
    params=(TEMPERATURE_PARAM, HUMIDITY_PARAM, INTERVAL_PARAM, DRY_BELOW_PARAM, HUMID_ABOVE_PARAM, TIME_RANGE_PARAM),
    run=run,
)
