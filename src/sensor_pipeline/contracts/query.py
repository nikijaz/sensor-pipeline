from __future__ import annotations

from collections.abc import Iterable
from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError, field_validator, model_validator

from sensor_pipeline.contracts.common import (
    ErrorResponse,
    ListStreamsResponse,
    StreamEntry,
    TableData,
    WireModel,
)

ControlKind = Literal["multiselect", "select", "timerange", "number", "checkbox"]

PICKER_CONTROLS: tuple[str, ...] = ("select", "multiselect")


class ParamSpec(WireModel):
    """One analysis setting, describing the control the UI builds for it."""

    name: str
    label: str
    control: ControlKind
    help: str | None = None
    options_source: Literal["streams"] | None = None
    options_filter: dict[str, str] | None = None
    default: Any = None
    minimum: float | None = None
    maximum: float | None = None
    step: float | None = None

    @model_validator(mode="after")
    def _picker_bindings(self) -> ParamSpec:
        """Reject declarations whose control and options fields disagree."""
        if self.control in PICKER_CONTROLS and self.options_source is None:
            raise ValueError(f"'{self.control}' needs options_source='streams'")
        if self.options_source is not None and self.control not in PICKER_CONTROLS:
            raise ValueError("options_source is only valid for stream pickers (select/multiselect)")
        if self.options_filter is not None and self.options_source != "streams":
            raise ValueError("options_filter requires options_source='streams'")
        return self

    def accepts(self, entry: StreamEntry) -> bool:
        """Report whether a catalog entry passes this param's options filter."""
        if not self.options_filter:
            return True
        return all(entry.attrs.get(key) == value for key, value in self.options_filter.items())


def allowed_streams(spec: ParamSpec, entries: Iterable[StreamEntry]) -> list[str]:
    """The catalog names this param's declared attrs filter admits."""
    return [entry.name for entry in entries if spec.accepts(entry)]


class AnalysisInfo(WireModel):
    """A registry entry as served to the UI."""

    name: str
    description: str
    params: list[ParamSpec] = Field(default_factory=list)


class TimeRangeValue(WireModel):
    """The value of a timerange parameter: inclusive UTC days."""

    since: date | None = None
    until: date | None = None

    def wire(self) -> dict[str, str | None]:
        """The since/until mapping sent over the socket."""
        return {
            "since": self.since.isoformat() if self.since else None,
            "until": self.until.isoformat() if self.until else None,
        }


class _HintBody(BaseModel):
    """The hint keys a renderer needs, leaving the rest of the document free."""

    model_config = ConfigDict(extra="allow")

    mark: str
    encoding: dict[str, Any]


class ViewSpec(WireModel):
    """A data-less Vega-Lite chart suggestion."""

    grammar: Literal["vega-lite"]
    spec: dict[str, Any]

    @field_validator("spec")
    @classmethod
    def _hint_is_a_plottable_suggestion(cls, spec: dict[str, Any]) -> dict[str, Any]:
        """Require a mark and encodings, and reject embedded data."""
        if "data" in spec:
            raise ValueError("the query engine must not embed data in the view hint")
        try:
            _HintBody.model_validate(spec)
        except ValidationError as exc:
            raise ValueError(f"the view hint needs a 'mark' string and an 'encoding' object: {exc}") from exc
        return spec


class ListAnalysesResponse(WireModel):
    """The analysis registry listing."""

    analyses: list[AnalysisInfo]


class ListAnalysesCommand(WireModel):
    """Ask for the analysis registry listing."""

    command: Literal["list_analyses"]


class ListStreamsCommand(WireModel):
    """Ask for the stream catalog, proxied from the ingest layer."""

    command: Literal["list_streams"]


class QueryCommand(WireModel):
    """Run one analysis with these params."""

    command: Literal["run_query"]
    query: str
    params: dict[str, Any] = Field(default_factory=dict)


class QueryResponse(WireModel):
    """The result of one analysis run."""

    query: str
    data: TableData
    view: ViewSpec | None = None


QueryRequest = ListAnalysesCommand | ListStreamsCommand | QueryCommand
EngineReply = ListAnalysesResponse | ListStreamsResponse | QueryResponse | ErrorResponse

_COMMAND_ADAPTER = TypeAdapter(QueryRequest)
_REPLY_ADAPTER = TypeAdapter(EngineReply)


def parse_command(message: dict[str, Any]) -> QueryRequest:
    """Validate a raw request into one of this protocol's commands."""
    return _COMMAND_ADAPTER.validate_python(message)


def parse_reply(message: dict[str, Any]) -> EngineReply:
    """Validate an engine answer into one of this protocol's replies."""
    return _REPLY_ADAPTER.validate_python(message)
