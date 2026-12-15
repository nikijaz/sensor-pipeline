from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import polars as pl

from sensor_pipeline.contracts.common import StreamEntry
from sensor_pipeline.contracts.query import ParamSpec
from sensor_pipeline.query_engine.registry import TIME_RANGE_PARAM, Analysis, Params

STREAM_PARAM = ParamSpec(
    name="stream",
    label="Stream",
    control="select",
    options_source="streams",
    help="Any stream in the store, distribution needs no domain knowledge.",
)

BINS_PARAM = ParamSpec(
    name="bins",
    label="Bins",
    control="number",
    default=24,
    minimum=2,
    maximum=200,
    step=1,
    help="How many equal-width buckets span the observed range.",
)

DENSITY_PARAM = ParamSpec(
    name="density",
    label="Show share instead of counts",
    control="checkbox",
    default=False,
    help="Plot each bar as the fraction of readings in the window.",
)

_SCHEMA = {"bin_start": pl.Float64, "bin_end": pl.Float64, "count": pl.Int64, "share": pl.Float64}


def run(
    dataset: pl.DataFrame,
    params: Params,
    catalog: Mapping[str, StreamEntry],
) -> tuple[pl.DataFrame, dict[str, Any] | None]:
    stream = params.stream("stream")
    bins = params.integer("bins")
    density = params.flag("density")

    observed = (
        dataset.filter(pl.col("stream") == stream)
        .drop_nulls("value")
        .select(pl.len().alias("n"), pl.col("value").min().alias("lo"), pl.col("value").max().alias("hi"))
    )
    total = int(observed.get_column("n")[0])
    lo_raw, hi_raw = observed.get_column("lo")[0], observed.get_column("hi")[0]
    if total == 0 or lo_raw is None or hi_raw is None:
        return pl.DataFrame(schema=_SCHEMA), _view(stream, bins, density)

    lo, hi = float(lo_raw), float(hi_raw)
    if hi <= lo:
        hi = lo + 1.0
    width = (hi - lo) / bins

    table = (
        dataset.filter(pl.col("stream") == stream)
        .drop_nulls("value")
        .with_columns(((((pl.col("value") - lo) / width).floor().cast(pl.Int64)).clip(0, bins - 1)).alias("bin"))
        .group_by("bin")
        .len(name="count")
        .sort("bin")
        .with_columns(
            (lo + pl.col("bin") * width).cast(pl.Float64).alias("bin_start"),
            (lo + (pl.col("bin") + 1) * width).cast(pl.Float64).alias("bin_end"),
            (pl.col("count") / total).cast(pl.Float64).alias("share"),
        )
        .select("bin_start", "bin_end", "count", "share")
    )
    return table, _view(stream, bins, density)


def _view(stream: str, bins: int, density: bool) -> dict[str, Any]:
    field, label = ("share", "Share of readings") if density else ("count", "Readings")
    return {
        "mark": "bar",
        "encoding": {
            "x": {"field": "bin_start", "type": "quantitative", "title": "Reading value"},
            "y": {"field": field, "type": "quantitative", "title": label},
            "tooltip": [
                {"field": "bin_start", "type": "quantitative", "title": "From", "format": {"precision": 2}},
                {"field": "bin_end", "type": "quantitative", "title": "To", "format": {"precision": 2}},
                {"field": "count", "type": "quantitative", "title": "Readings"},
                {"field": "share", "type": "quantitative", "title": "Share", "format": {"precision": 3}},
            ],
        },
        "title": f"Value distribution of {stream} ({bins} bins)",
    }


ANALYSIS = Analysis(
    name="value_histogram",
    description="Histogram of one stream's readings.",
    params=(STREAM_PARAM, BINS_PARAM, DENSITY_PARAM, TIME_RANGE_PARAM),
    run=run,
)
