from __future__ import annotations

from sensor_pipeline.query_engine.analyses import below_threshold, dew_point, trend_forecast, value_histogram
from sensor_pipeline.query_engine.registry import Registry

REGISTRY = Registry(
    [
        value_histogram.ANALYSIS,
        below_threshold.ANALYSIS,
        dew_point.ANALYSIS,
        trend_forecast.ANALYSIS,
    ]
)
