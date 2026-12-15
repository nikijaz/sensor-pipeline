from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, NamedTuple, get_args

import polars as pl
from pydantic import TypeAdapter

from sensor_pipeline.contracts.common import StreamEntry
from sensor_pipeline.contracts.query import AnalysisInfo, ControlKind, ParamSpec, TimeRangeValue

RunFn = Callable[
    [pl.DataFrame, "Params", Mapping[str, StreamEntry]],
    tuple[pl.DataFrame, dict[str, Any] | None],
]


class ParamError(ValueError):
    """A request param does not match its declaration."""


class Params:
    """Typed access to params already validated against their declarations."""

    __slots__ = ("_values",)

    def __init__(self, values: Mapping[str, object]) -> None:
        """Keep a private copy of the validated values."""
        self._values = dict(values)

    def stream(self, name: str) -> str:
        """A single selected stream name."""
        value = self._values.get(name)
        if not isinstance(value, str):
            raise ParamError(f"param '{name}': expected a stream name, got {type(value).__name__}")
        if not value:
            raise ParamError(f"param '{name}': no stream selected")
        return value

    def streams(self, name: str) -> list[str]:
        """The selected stream names, possibly empty."""
        value = self._values.get(name)
        if not isinstance(value, list):
            raise ParamError(f"param '{name}': expected a list of stream names, got {type(value).__name__}")
        names: list[str] = []
        for item in value:
            if not isinstance(item, str):
                raise ParamError(f"param '{name}': expected a list of stream names")
            names.append(item)
        return names

    def number(self, name: str) -> float:
        """A numeric param as a float."""
        value = self._values.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ParamError(f"param '{name}': expected a number, got {type(value).__name__}")
        return float(value)

    def integer(self, name: str) -> int:
        """A numeric param that must hold a whole number."""
        value = self.number(name)
        if not value.is_integer():
            raise ParamError(f"param '{name}': expected a whole number, got {value:g}")
        return int(value)

    def flag(self, name: str) -> bool:
        """A boolean param."""
        value = self._values.get(name)
        if not isinstance(value, bool):
            raise ParamError(f"param '{name}': expected a boolean, got {type(value).__name__}")
        return value

    def time_range(self, name: str) -> TimeRangeValue | None:
        """The requested window, or None when no bounds were given."""
        value = self._values.get(name)
        if value is None:
            return None
        if not isinstance(value, TimeRangeValue):
            raise ParamError(f"param '{name}': expected a time range, got {type(value).__name__}")
        return value


@dataclass(frozen=True)
class Analysis:
    """One registered analysis: UI metadata plus the computation."""

    name: str
    description: str
    params: tuple[ParamSpec, ...]
    run: RunFn

    def info(self) -> AnalysisInfo:
        """The registry entry as served to the presentation layer."""
        return AnalysisInfo(name=self.name, description=self.description, params=list(self.params))


class Registry:
    """Ordered name-to-analysis mapping."""

    def __init__(self, analyses: list[Analysis]) -> None:
        """Index the analyses by name, rejecting duplicate names."""
        self._by_name: dict[str, Analysis] = {}
        for analysis in analyses:
            if analysis.name in self._by_name:
                raise ValueError(f"duplicate analysis name: {analysis.name}")
            self._by_name[analysis.name] = analysis

    def all(self) -> list[Analysis]:
        """Every registered analysis, in declaration order."""
        return list(self._by_name.values())

    def get(self, name: str) -> Analysis | None:
        """Look up one analysis by name."""
        return self._by_name.get(name)


TIME_RANGE_PARAM = ParamSpec(
    name="time_range",
    label="Time range (UTC days)",
    control="timerange",
    help="Inclusive calendar days; bounds how much data the engine fetches.",
)

_TIME_RANGE_ADAPTER = TypeAdapter(TimeRangeValue)


def _coerce_timerange(spec: ParamSpec, raw: object) -> object:
    """Turn a since/until mapping into a TimeRangeValue."""
    try:
        return _TIME_RANGE_ADAPTER.validate_python(raw)
    except ValueError as exc:
        raise ParamError(f"param '{spec.name}': {exc}") from exc


def _coerce_stream_name(spec: ParamSpec, raw: object) -> object:
    """Accept only a single stream name."""
    if not isinstance(raw, str):
        raise ParamError(f"param '{spec.name}': expected a stream name")
    return raw


def _coerce_stream_list(spec: ParamSpec, raw: object) -> object:
    """Accept only a list of stream names."""
    if not isinstance(raw, list) or not all(isinstance(item, str) for item in raw):
        raise ParamError(f"param '{spec.name}': expected a list of strings")
    return raw


def _coerce_number(spec: ParamSpec, raw: object) -> object:
    """Accept a number inside the declared bounds."""
    if not isinstance(raw, (int, float)) or isinstance(raw, bool):
        raise ParamError(f"param '{spec.name}': expected a number")
    if spec.minimum is not None and raw < spec.minimum:
        raise ParamError(f"param '{spec.name}': below minimum {spec.minimum}")
    if spec.maximum is not None and raw > spec.maximum:
        raise ParamError(f"param '{spec.name}': above maximum {spec.maximum}")
    return raw


def _coerce_boolean(spec: ParamSpec, raw: object) -> object:
    """Accept only a boolean."""
    if not isinstance(raw, bool):
        raise ParamError(f"param '{spec.name}': expected a boolean")
    return raw


def _default_stream_list(spec: ParamSpec) -> object:
    """An omitted multiselect takes its declared list, or nothing."""
    return list(spec.default) if isinstance(spec.default, list) else []


def _default_stream_name(spec: ParamSpec) -> object:
    """An omitted select takes its declared name, or nothing."""
    return spec.default if isinstance(spec.default, str) else ""


def _default_number(spec: ParamSpec) -> object:
    """An omitted number takes its declared numeric default."""
    if isinstance(spec.default, (int, float)) and not isinstance(spec.default, bool):
        return spec.default
    raise ParamError(f"param '{spec.name}': a number param needs a numeric default")


def _default_boolean(spec: ParamSpec) -> object:
    """An omitted checkbox takes its declared truth."""
    return bool(spec.default)


def _default_as_declared(spec: ParamSpec) -> object:
    """An omitted timerange takes its declared default as-is."""
    return spec.default


class _Control(NamedTuple):
    """How one control kind validates a sent value and fills an omitted one."""

    coerce: Callable[[ParamSpec, object], object]
    default: Callable[[ParamSpec], object]


_CONTROLS: Mapping[ControlKind, _Control] = {
    "multiselect": _Control(coerce=_coerce_stream_list, default=_default_stream_list),
    "select": _Control(coerce=_coerce_stream_name, default=_default_stream_name),
    "timerange": _Control(coerce=_coerce_timerange, default=_default_as_declared),
    "number": _Control(coerce=_coerce_number, default=_default_number),
    "checkbox": _Control(coerce=_coerce_boolean, default=_default_boolean),
}

_uncovered = set(get_args(ControlKind)) - set(_CONTROLS)
if _uncovered:
    raise RuntimeError(f"control kinds without coercion rules: {sorted(_uncovered)}")


def _coerce_param(spec: ParamSpec, raw: object) -> object:
    """Validate one raw param against its declaration."""
    control = _CONTROLS[spec.control]
    if raw is None:
        return control.default(spec)
    return control.coerce(spec, raw)


def validate_params(specs: tuple[ParamSpec, ...], raw: Mapping[str, object]) -> Params:
    """Check raw params against an analysis declaration and return their view."""
    known = {spec.name for spec in specs}
    unexpected = sorted(set(raw) - known)
    if unexpected:
        raise ParamError(f"unknown params: {', '.join(unexpected)}")
    return Params({spec.name: _coerce_param(spec, raw.get(spec.name)) for spec in specs})


def picker_selections(spec: ParamSpec, params: Params) -> list[str]:
    """The stream names a picker param holds, honoring its cardinality."""
    if spec.control == "select":
        return [params.stream(spec.name)]
    return params.streams(spec.name)
