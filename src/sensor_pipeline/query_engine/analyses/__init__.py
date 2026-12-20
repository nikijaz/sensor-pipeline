from __future__ import annotations

from sensor_pipeline.query_engine.analyses import (
    below_threshold,
    condensation_risk,
    correlation,
    daily_profile,
    dew_point,
    missing_values,
    outliers,
    summary_stats,
    value_histogram,
)
from sensor_pipeline.query_engine.registry import Registry

REGISTRY = Registry(
    [
        value_histogram.ANALYSIS,
        below_threshold.ANALYSIS,
        dew_point.ANALYSIS,
        condensation_risk.ANALYSIS,
        missing_values.ANALYSIS,
        summary_stats.ANALYSIS,
        outliers.ANALYSIS,
        daily_profile.ANALYSIS,
        correlation.ANALYSIS,
    ]
)
