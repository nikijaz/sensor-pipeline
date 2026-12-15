from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import polars as pl

from sensor_pipeline.contracts.common import StreamEntry
from sensor_pipeline.contracts.query import ParamSpec
from sensor_pipeline.query_engine.registry import TIME_RANGE_PARAM, Analysis, Params

_REQUIRED_ATTRS = {"unit": "C"}

STREAMS_PARAM = ParamSpec(
    name="streams",
    label="Streams",
    control="multiselect",
    options_source="streams",
    options_filter=_REQUIRED_ATTRS,
    help="Only streams tagged as Celsius qualify.",
)

THRESHOLD_PARAM = ParamSpec(
    name="threshold",
    label="Threshold",
    control="number",
    default=0.0,
    step=0.5,
    help="Count the readings strictly below this value.",
)

_SCHEMA = {"stream": pl.String, "day": pl.String, "points": pl.Int64, "below": pl.Int64, "share": pl.Float64}


def run(
    dataset: pl.DataFrame,
    params: Params,
    catalog: Mapping[str, StreamEntry],
) -> tuple[pl.DataFrame, dict[str, Any] | None]:
    threshold = params.number("threshold")
    picked = params.streams("streams")
    present = sorted(dataset.get_column("stream").unique().to_list()) if dataset.height else []
    _require_celsius(present, catalog)

    if not present:
        return pl.DataFrame(schema=_SCHEMA), _view(threshold, _unit_label(picked, catalog))

    table = (
        dataset.drop_nulls("value")
        .with_columns(pl.col("time").dt.date().cast(pl.String).alias("day"))
        .group_by("stream", "day")
        .agg(
            pl.len().cast(pl.Int64).alias("points"),
            (pl.col("value") < threshold).sum().cast(pl.Int64).alias("below"),
        )
        .with_columns((pl.col("below") / pl.col("points")).cast(pl.Float64).alias("share"))
        .sort("stream", "day")
    )
    return table, _view(threshold, _unit_label(table.get_column("stream").unique().to_list(), catalog))


def _require_celsius(streams: Sequence[str], catalog: Mapping[str, StreamEntry]) -> None:
    for name in streams:
        entry = catalog.get(name)
        unit = entry.attrs.get("unit") if entry is not None else None
        if unit is not None and unit != _REQUIRED_ATTRS["unit"]:
            raise ValueError(f"threshold is a Celsius statement, but '{name}' is tagged unit '{unit}'")


def _unit_label(streams: Sequence[str], catalog: Mapping[str, StreamEntry]) -> str | None:
    units = {catalog[name].attrs.get("unit") for name in streams if name in catalog}
    known = sorted(unit for unit in units if unit)
    if len(known) == 1:
        return known[0]
    return _REQUIRED_ATTRS.get("unit") if known else None


def _view(threshold: float, unit: str | None) -> dict[str, Any]:
    label = f"Readings below {threshold:g} ({unit})" if unit else f"Readings below {threshold:g}"
    return {
        "mark": "rect",
        "encoding": {
            "x": {"field": "day", "type": "ordinal", "title": "Day (UTC)"},
            "y": {"field": "stream", "type": "nominal", "title": None},
            "color": {
                "field": "share",
                "type": "quantitative",
                "title": "Share below",
                "scale": {"domain": [0, 1]},
            },
            "tooltip": [
                {"field": "stream", "type": "nominal"},
                {"field": "day", "type": "ordinal"},
                {"field": "below", "type": "quantitative", "title": "Below threshold"},
                {"field": "points", "type": "quantitative", "title": "Readings"},
                {"field": "share", "type": "quantitative", "title": "Share", "format": {"precision": 3}},
            ],
        },
        "title": label,
    }


ANALYSIS = Analysis(
    name="below_threshold",
    description="Heatmap of how much of each day stayed under a chosen Celsius threshold.",
    params=(STREAMS_PARAM, THRESHOLD_PARAM, TIME_RANGE_PARAM),
    run=run,
)
