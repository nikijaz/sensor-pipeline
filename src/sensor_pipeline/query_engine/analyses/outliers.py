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
    help="Each stream is scored against its own readings, so units never mix.",
)

IQR_PARAM = ParamSpec(
    name="use_iqr",
    label="Use IQR fences instead of z-score",
    control="checkbox",
    default=False,
    help="Tukey fences around the quartiles resist the outliers they look for, z-score assumes a bell curve.",
)

Z_THRESHOLD_PARAM = ParamSpec(
    name="z_threshold",
    label="Z-score threshold",
    control="number",
    default=3.0,
    minimum=1.0,
    maximum=10.0,
    step=0.5,
    help="Flag readings more than this many standard deviations from the mean.",
)

IQR_K_PARAM = ParamSpec(
    name="iqr_k",
    label="IQR multiplier",
    control="number",
    default=1.5,
    minimum=0.5,
    maximum=10.0,
    step=0.5,
    help="Flag readings more than this many IQRs below Q1 or above Q3.",
)

BY_HOUR_PARAM = ParamSpec(
    name="by_hour",
    label="Compare against the same hour of day",
    control="checkbox",
    default=True,
    help="Score each reading against readings from the same UTC hour, so the daily cycle is not flagged.",
)

MAX_OUTLIERS_PARAM = ParamSpec(
    name="max_outliers",
    label="Max outliers returned",
    control="number",
    default=200,
    minimum=10,
    maximum=1000,
    step=10,
    help="Keep only the most extreme flagged readings, ranked by absolute score.",
)

CONTEXT_PARAM = ParamSpec(
    name="context",
    label="Add hourly means for context",
    control="checkbox",
    default=True,
    help="Add one row per stream and clock hour, so the chart shows the normal course behind the outliers.",
)

_OUTLIER = "outlier"
_HOURLY_MEAN = "hourly mean"

_SCHEMA = {
    "stream": pl.String,
    "time": pl.String,
    "kind": pl.String,
    "value": pl.Float64,
    "lower": pl.Float64,
    "upper": pl.Float64,
    "score": pl.Float64,
}

_WIRE_TIME = "%Y-%m-%dT%H:%M:%SZ"


def run(
    dataset: pl.DataFrame,
    params: Params,
    catalog: Mapping[str, StreamEntry],
) -> tuple[pl.DataFrame, dict[str, Any] | None]:
    use_iqr = params.flag("use_iqr")
    z_threshold = params.number("z_threshold")
    iqr_k = params.number("iqr_k")
    by_hour = params.flag("by_hour")
    max_outliers = params.integer("max_outliers")
    context = params.flag("context")
    view = _view(use_iqr, z_threshold, iqr_k, by_hour)

    picked = params.streams("streams")
    readings = dataset.filter(pl.col("stream").is_in(picked)).drop_nulls("value")
    if readings.height == 0:
        return pl.DataFrame(schema=_SCHEMA), view

    groups = ["stream", "hour"] if by_hour else ["stream"]
    readings = readings.with_columns(pl.col("time").dt.hour().alias("hour"))
    scored = readings.with_columns(*(_iqr_columns(iqr_k, groups) if use_iqr else _z_columns(z_threshold, groups)))

    flagged = (
        scored.filter((pl.col("value") < pl.col("lower")) | (pl.col("value") > pl.col("upper")))
        .sort(pl.col("score").abs(), descending=True)
        .head(max_outliers)
        .with_columns(pl.lit(_OUTLIER).alias("kind"))
    )
    parts = [flagged]
    if context:
        parts.append(
            scored.group_by("stream", pl.col("time").dt.truncate("1h"))
            .agg(pl.col("value", "lower", "upper").mean())
            .with_columns(pl.lit(_HOURLY_MEAN).alias("kind"), pl.lit(None, dtype=pl.Float64).alias("score"))
        )

    table = pl.concat(
        part.with_columns(pl.col("time").dt.strftime(_WIRE_TIME)).select(
            pl.col(name).cast(dtype) for name, dtype in _SCHEMA.items()
        )
        for part in parts
    )
    return table.sort("stream", "time", "kind"), view


def _z_columns(threshold: float, groups: list[str]) -> list[pl.Expr]:
    """Fences at mean plus or minus threshold standard deviations, and the z-score itself."""
    mean = pl.col("value").mean().over(groups)
    sd = pl.col("value").std().over(groups).fill_null(0.0)
    return [
        (mean - threshold * sd).alias("lower"),
        (mean + threshold * sd).alias("upper"),
        pl.when(sd > 0).then((pl.col("value") - mean) / sd).otherwise(0.0).alias("score"),
    ]


def _iqr_columns(k: float, groups: list[str]) -> list[pl.Expr]:
    """Tukey fences at Q1 - k*IQR and Q3 + k*IQR, scored as distance from the median in IQRs."""
    q1 = pl.col("value").quantile(0.25, interpolation="linear").over(groups)
    q3 = pl.col("value").quantile(0.75, interpolation="linear").over(groups)
    median = pl.col("value").median().over(groups)
    iqr = q3 - q1
    return [
        (q1 - k * iqr).alias("lower"),
        (q3 + k * iqr).alias("upper"),
        pl.when(iqr > 0).then((pl.col("value") - median) / iqr).otherwise(0.0).alias("score"),
    ]


def _view(use_iqr: bool, z_threshold: float, iqr_k: float, by_hour: bool) -> dict[str, Any]:
    rule = f"{iqr_k:g}×IQR fences" if use_iqr else f"|z| > {z_threshold:g}"
    baseline = "same-hour baseline" if by_hour else "whole-window baseline"
    score_title = "Score (IQRs from median)" if use_iqr else "Z-score"
    return {
        "mark": "circle",
        "encoding": {
            "x": {"field": "time", "type": "temporal", "title": "Time (UTC)"},
            "y": {"field": "value", "type": "quantitative", "title": "Reading", "scale": {"zero": False}},
            "row": {"field": "stream", "type": "nominal", "title": None},
            "color": {
                "field": "kind",
                "type": "nominal",
                "title": None,
                "scale": {"domain": [_HOURLY_MEAN, _OUTLIER], "range": ["#9ca3af", "#dc2626"]},
            },
            "size": {"condition": {"test": f"datum.kind === '{_OUTLIER}'", "value": 40}, "value": 10},
            "order": {"field": "kind", "type": "nominal"},
            "tooltip": [
                {"field": "stream", "type": "nominal"},
                {"field": "kind", "type": "nominal", "title": "Row"},
                {"field": "time", "type": "temporal", "format": "%Y-%m-%d %H:%M"},
                {"field": "value", "type": "quantitative", "title": "Reading", "format": ".2f"},
                {"field": "lower", "type": "quantitative", "title": "Lower fence", "format": ".2f"},
                {"field": "upper", "type": "quantitative", "title": "Upper fence", "format": ".2f"},
                {"field": "score", "type": "quantitative", "title": score_title, "format": ".2f"},
            ],
        },
        "resolve": {"scale": {"y": "independent"}},
        "title": f"Outliers by {rule}, {baseline}",
    }


ANALYSIS = Analysis(
    name="outliers",
    description="The most extreme z-score or IQR outliers per stream, plotted over hourly means.",
    params=(
        STREAMS_PARAM,
        IQR_PARAM,
        Z_THRESHOLD_PARAM,
        IQR_K_PARAM,
        BY_HOUR_PARAM,
        MAX_OUTLIERS_PARAM,
        CONTEXT_PARAM,
        TIME_RANGE_PARAM,
    ),
    run=run,
)
