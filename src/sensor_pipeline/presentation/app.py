from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Callable, Mapping
from datetime import date, timedelta
from pathlib import Path
from typing import Any, get_args

import altair as alt
import streamlit as st
from pydantic import BaseModel

from sensor_pipeline.contracts import query, settings, transport
from sensor_pipeline.contracts.common import ErrorCode, ErrorResponse, StreamEntry, TableData
from sensor_pipeline.contracts.query import AnalysisInfo, ControlKind, ParamSpec, TimeRangeValue


class EngineUnavailable(RuntimeError):
    """The engine was unreachable, refused the command, or broke its contract."""

    def __init__(self, code: ErrorCode, message: str) -> None:
        """Record the wire code alongside the message."""
        super().__init__(message)
        self.code: ErrorCode = code
        self.message = message


def _ask(command: BaseModel) -> query.EngineReply:
    """Send one command to the engine and return its typed reply."""
    try:
        reply = transport.exchange(settings.query_socket_path(), command, query.parse_reply, "query engine")
    except transport.RpcError as exc:
        raise EngineUnavailable(exc.code, exc.message) from exc
    if isinstance(reply, ErrorResponse):
        raise EngineUnavailable(reply.error.code, reply.error.message)
    return reply


def _expect[ReplyT](reply: query.EngineReply, expected: type[ReplyT], what: str) -> ReplyT:
    """Narrow a reply to the model this call expects."""
    if not isinstance(reply, expected):
        raise EngineUnavailable("protocol_error", f"expected {what}, got {type(reply).__name__}")
    return reply


@st.cache_data(ttl=30, show_spinner=False)
def list_analyses() -> list[AnalysisInfo]:
    """The registry listing from the engine."""
    reply = _ask(query.ListAnalysesCommand(command="list_analyses"))
    return _expect(reply, query.ListAnalysesResponse, "an analysis listing").analyses


@st.cache_data(ttl=30, show_spinner=False)
def list_streams() -> list[StreamEntry]:
    """The stream catalog proxied by the engine."""
    reply = _ask(query.ListStreamsCommand(command="list_streams"))
    return _expect(reply, query.ListStreamsResponse, "a stream catalog").streams


def run_query(name: str, params: dict[str, Any]) -> query.QueryResponse:
    """Run one analysis with these settings."""
    reply = _ask(query.QueryCommand(command="run_query", query=name, params=params))
    return _expect(reply, query.QueryResponse, "a query response")


def _table_records(table: TableData) -> list[dict[str, Any]]:
    """Rows as column dicts, the shape charts and tables both take."""
    return [dict(zip(table.columns, row, strict=True)) for row in table.rows]


def _render_chart(name: str, view: query.ViewSpec, table: TableData) -> None:
    """Merge the result table into the hint and render it."""
    spec = {**view.spec, "data": {"values": _table_records(table)}}
    st.altair_chart(alt.Chart.from_dict(spec), key=f"chart-{name}", width="stretch")


def _render_response(response: query.QueryResponse, analysis: str) -> None:
    """Show the chart the analysis suggested, then the table."""
    if response.view is not None:
        _render_chart(analysis, response.view, response.data)
    else:
        st.info("This analysis did not suggest a chart; showing the table.")
    with st.expander("Result table", expanded=response.view is None):
        st.dataframe(_table_records(response.data), width="stretch")
    st.caption(f"{len(response.data.rows)} rows")


def _stream_label(entry: StreamEntry) -> str:
    """Picker label: the stream name plus its attrs."""
    if not entry.attrs:
        return entry.name
    tags = " · ".join(f"{key}:{value}" for key, value in sorted(entry.attrs.items()))
    return f"{entry.name}   ({tags})"


def _picker_options(spec: ParamSpec, catalog: list[StreamEntry]) -> list[str]:
    """The stream names this param allows."""
    return query.allowed_streams(spec, catalog)


def _stream_format_func(catalog: list[StreamEntry]) -> Callable[[str], str]:
    """A name-to-label lookup shared by the picker widgets."""
    labels = {entry.name: _stream_label(entry) for entry in catalog}
    return lambda name: labels[name]


def _render_select(spec: ParamSpec, catalog: list[StreamEntry]) -> object:
    """Render a single-stream picker."""
    options = _picker_options(spec, catalog)
    if not options:
        st.warning(f"No streams match '{spec.label}'.")
        return None
    index = options.index(spec.default) if spec.default in options else 0
    return st.selectbox(
        spec.label,
        options,
        index=index,
        format_func=_stream_format_func(catalog),
        key=f"param-{spec.name}",
        help=spec.help,
    )


def _render_multiselect(spec: ParamSpec, catalog: list[StreamEntry]) -> object:
    """Render a multi-stream picker."""
    options = _picker_options(spec, catalog)
    default = [s for s in (spec.default or options) if s in options]
    return st.multiselect(
        spec.label,
        options,
        default=default,
        format_func=_stream_format_func(catalog),
        key=f"param-{spec.name}",
        help=spec.help,
    )


def _render_timerange(spec: ParamSpec, catalog: list[StreamEntry]) -> object:
    """Render a UTC day-range picker."""
    today = date.today()
    picked = st.date_input(
        spec.label, value=(today - timedelta(days=7), today), key=f"param-{spec.name}", help=spec.help
    )
    picks = list(picked) if isinstance(picked, tuple) else [picked]
    if not picks:
        picks = [today]
    return TimeRangeValue(since=picks[0], until=picks[-1]).wire()


def _render_number(spec: ParamSpec, catalog: list[StreamEntry]) -> object:
    """Render a numeric input honoring the declared bounds."""
    is_int = all(v is None or isinstance(v, int) for v in (spec.default, spec.minimum, spec.maximum, spec.step))
    fallback = 0 if is_int else 0.0
    value: Any = (
        spec.default if isinstance(spec.default, (int, float)) and not isinstance(spec.default, bool) else fallback
    )
    if is_int:
        return st.number_input(
            spec.label,
            value=int(value),
            min_value=int(spec.minimum) if spec.minimum is not None else None,
            max_value=int(spec.maximum) if spec.maximum is not None else None,
            step=int(spec.step) if spec.step else 1,
            key=f"param-{spec.name}",
            help=spec.help,
        )
    return st.number_input(
        spec.label,
        value=float(value),
        min_value=float(spec.minimum) if spec.minimum is not None else None,
        max_value=float(spec.maximum) if spec.maximum is not None else None,
        step=float(spec.step) if spec.step else 1.0,
        key=f"param-{spec.name}",
        help=spec.help,
    )


def _render_checkbox(spec: ParamSpec, catalog: list[StreamEntry]) -> object:
    """Render a checkbox."""
    return st.checkbox(spec.label, value=bool(spec.default), key=f"param-{spec.name}", help=spec.help)


_RENDERERS: Mapping[ControlKind, Callable[[ParamSpec, list[StreamEntry]], object]] = {
    "select": _render_select,
    "multiselect": _render_multiselect,
    "timerange": _render_timerange,
    "number": _render_number,
    "checkbox": _render_checkbox,
}

_uncovered = set(get_args(ControlKind)) - set(_RENDERERS)
if _uncovered:
    raise RuntimeError(f"control kinds without a renderer: {sorted(_uncovered)}")


def _control(spec: ParamSpec, catalog: list[StreamEntry]) -> object:
    """Render one control from its declaration."""
    return _RENDERERS[spec.control](spec, catalog)


def _app() -> None:
    """The Streamlit page: pick an analysis, set its params, run it."""
    st.set_page_config(page_title="Sensor Analytics", layout="wide")
    st.title("Sensor Pipeline")

    try:
        analyses = list_analyses()
    except EngineUnavailable as exc:
        st.error(f"Query engine unavailable [{exc.code}]: {exc.message}")
        st.stop()
    if not analyses:
        st.warning("No analyses are registered yet.")
        st.stop()

    by_name = {info.name: info for info in analyses}
    chosen = st.sidebar.selectbox("Analysis", [info.name for info in analyses])
    info = by_name[chosen]
    st.sidebar.caption(info.description)

    try:
        catalog = list_streams()
    except EngineUnavailable as exc:
        catalog = []
        st.sidebar.warning(f"Streams unavailable: {exc.message}")

    params: dict[str, Any] = {spec.name: _control(spec, catalog) for spec in info.params}

    if st.button("Run", type="primary"):
        with st.spinner("Query engine working..."):
            try:
                response = run_query(chosen, params)
            except EngineUnavailable as exc:
                st.session_state["last"] = None
                st.session_state["last_for"] = None
                st.error(f"[{exc.code}] {exc.message}")
            else:
                st.session_state["last"] = response
                st.session_state["last_for"] = chosen

    last = st.session_state.get("last")
    if last is not None and st.session_state.get("last_for") == chosen:
        _render_response(last, chosen)
    else:
        st.info("Pick settings, then run the analysis.")


def main() -> None:
    """Launch Streamlit on this file."""
    here = Path(__file__).resolve()
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(here.parents[2]), env.get("PYTHONPATH", "")]))
    sys.exit(
        subprocess.call(
            [
                sys.executable,
                "-m",
                "streamlit",
                "run",
                "--server.headless",
                "true",
                "--browser.gatherUsageStats",
                "false",
                str(here),
            ],
            env=env,
        )
    )


if __name__ == "__main__":
    _app()
