from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import polars as pl

from sensor_pipeline.contracts.common import StreamEntry
from sensor_pipeline.contracts.query import ParamSpec
from sensor_pipeline.query_engine.registry import TIME_RANGE_PARAM, Analysis, ParamError, Params

_MIN_PAIRS = 20

X_PARAM = ParamSpec(
    name="x",
    label="Stream X",
    control="select",
    options_source="streams",
    help="The stream plotted on the horizontal axis.",
)

Y_PARAM = ParamSpec(
    name="y",
    label="Stream Y",
    control="select",
    options_source="streams",
    help="The stream plotted on the vertical axis.",
)

INTERVAL_PARAM = ParamSpec(
    name="interval",
    label="Average over (minutes)",
    control="number",
    default=60,
    minimum=1,
    maximum=1440,
    step=1,
    help="Both streams are averaged into buckets of this size before pairing. Hourly averages suit daily cycles.",
)


def run(
    dataset: pl.DataFrame,
    params: Params,
    catalog: Mapping[str, StreamEntry],
) -> tuple[pl.DataFrame, dict[str, Any] | None]:
    x_stream = params.stream("x")
    y_stream = params.stream("y")
    if x_stream == y_stream:
        raise ParamError("pick two different streams, a stream against itself always gives r = 1")
    every = f"{params.integer('interval')}m"

    xs = _bucketed(dataset, x_stream, every, "x")
    ys = _bucketed(dataset, y_stream, every, "y")
    pairs = xs.join(ys, on="bucket", how="inner").sort("bucket")
    if pairs.height < _MIN_PAIRS:
        raise ParamError(
            f"only {pairs.height} aligned buckets, need at least {_MIN_PAIRS}. "
            "Widen the time range or shorten the averaging interval."
        )

    stats = pairs.select(
        pl.corr(pl.col("x"), pl.col("y")).alias("r"),
        pl.col("x").std().alias("sx"),
        pl.col("y").std().alias("sy"),
    ).row(0)
    r, sx, sy = float(stats[0]), float(stats[1]), float(stats[2])
    if not (math.isfinite(r) and sx > 0 and sy > 0):
        raise ParamError("a selected stream has no variation in this window, so no correlation can be computed")

    slope = r * sy / sx
    table = pairs.select(
        pl.col("bucket").dt.strftime("%Y-%m-%dT%H:%M:%SZ").alias("time"),
        pl.col("x").round(2),
        pl.col("y").round(2),
    )
    return table, _view(x_stream, y_stream, r, slope, pairs.height)


def _bucketed(dataset: pl.DataFrame, stream: str, every: str, column: str) -> pl.DataFrame:
    return (
        dataset.filter(pl.col("stream") == stream)
        .drop_nulls("value")
        .with_columns(pl.col("time").dt.truncate(every).alias("bucket"))
        .group_by("bucket")
        .agg(pl.col("value").mean().alias(column))
    )


def _view(x_stream: str, y_stream: str, r: float, slope: float, pairs: int) -> dict[str, Any]:
    return {
        "mark": "circle",
        "encoding": {
            "x": {"field": "x", "type": "quantitative", "title": x_stream, "scale": {"zero": False}},
            "y": {"field": "y", "type": "quantitative", "title": y_stream, "scale": {"zero": False}},
            "color": {"field": "time", "type": "temporal", "title": "Time (UTC)", "scale": {"type": "utc"}},
            "tooltip": [
                {"field": "time", "type": "temporal", "title": "Time", "format": "%Y-%m-%d %H:%M"},
                {"field": "x", "type": "quantitative", "title": x_stream},
                {"field": "y", "type": "quantitative", "title": y_stream},
            ],
        },
        "title": f"{x_stream} vs {y_stream}: r = {r:.2f}, slope {slope:.2f}, {pairs} pairs",
    }


ANALYSIS = Analysis(
    name="correlation",
    description="Pearson correlation between two streams, averaged into buckets and plotted as a scatter.",
    params=(X_PARAM, Y_PARAM, INTERVAL_PARAM, TIME_RANGE_PARAM),
    run=run,
)
