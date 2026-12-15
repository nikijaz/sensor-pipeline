from __future__ import annotations

import json
import logging
import socket
import socketserver
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

from sensor_pipeline.contracts.common import ErrorCode, error_response

logger = logging.getLogger(__name__)

_MAX_LINE_BYTES = 256 * 1024 * 1024

_REQUEST_TIMEOUT_S = 60.0
_SERVER_TIMEOUT_S = 120.0
_PROBE_TIMEOUT_S = 1.0

Handler = Callable[[dict[str, Any]], BaseModel]


class TransportError(RuntimeError):
    """The peer could not be reached, or stalled."""


class BadReplyError(TransportError):
    """The peer accepted the connection but never answered with a JSON object."""


class RpcError(RuntimeError):
    """A command failed on the wire or its reply broke the protocol's contract."""

    def __init__(self, code: ErrorCode, message: str) -> None:
        """Record the wire code alongside the message."""
        super().__init__(message)
        self.code: ErrorCode = code
        self.message = message


def _encode(message: BaseModel) -> bytes:
    """Serialize one wire model into a JSON line."""
    return json.dumps(message.model_dump(mode="json"), allow_nan=False).encode("utf-8") + b"\n"


def request(socket_path: Path, payload: BaseModel) -> dict[str, Any]:
    """Send one model and return the reply as a dict."""
    try:
        with (
            closing(socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)) as client,
            closing(client.makefile("rwb")) as stream,
        ):
            client.settimeout(_REQUEST_TIMEOUT_S)
            client.connect(str(socket_path))
            stream.write(_encode(payload))
            stream.flush()
            line = stream.readline(_MAX_LINE_BYTES)
            if not line:
                raise BadReplyError(f"server on {socket_path} closed the connection without answering")
            try:
                decoded = json.loads(line)
            except json.JSONDecodeError as exc:
                raise BadReplyError(f"server on {socket_path} answered with invalid JSON: {exc}") from exc
            if not isinstance(decoded, dict):
                raise BadReplyError(f"server on {socket_path} answered with {type(decoded).__name__}, not an object")
            return decoded
    except OSError as exc:
        raise TransportError(f"cannot talk to {socket_path}: {exc}") from exc


def exchange[ModelT](
    socket_path: Path,
    command: BaseModel,
    parse: Callable[[dict[str, Any]], ModelT],
    service: str,
) -> ModelT:
    """Send one command and return the reply parsed against its protocol, or raise RpcError."""
    try:
        message = request(socket_path, command)
    except BadReplyError as exc:
        raise RpcError("protocol_error", str(exc)) from exc
    except TransportError as exc:
        raise RpcError("unreachable", str(exc)) from exc
    try:
        return parse(message)
    except ValidationError as exc:
        raise RpcError("protocol_error", f"{service} answered outside its contract: {exc}") from exc


def _reject_live_socket(socket_path: Path) -> None:
    """Delete a stale socket file, refusing to displace a live server."""
    if not socket_path.exists():
        return
    with closing(socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)) as probe:
        probe.settimeout(_PROBE_TIMEOUT_S)
        try:
            probe.connect(str(socket_path))
        except OSError:
            socket_path.unlink()
            return
    raise TransportError(f"{socket_path} is already served by a live process; stop it first")


def serve(socket_path: Path, handler: Handler) -> None:
    """Serve `handler` on `socket_path` until interrupted."""
    socket_path.parent.mkdir(parents=True, exist_ok=True)
    _reject_live_socket(socket_path)

    class _LineHandler(socketserver.BaseRequestHandler):
        def handle(self) -> None:
            """Answer exactly one request line, whatever the handler does."""
            self.request.settimeout(_SERVER_TIMEOUT_S)
            stream = self.request.makefile("rwb")
            try:
                line = stream.readline(_MAX_LINE_BYTES)
                if not line:
                    return
                try:
                    response = _dispatch(handler, line)
                except Exception as exc:
                    logger.exception("failed to handle request")
                    response = error_response("internal", str(exc))
                stream.write(_encode(response))
                stream.flush()
            except OSError:
                logger.warning("peer vanished before the response was read")
            finally:
                stream.close()

    class _Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
        daemon_threads = True
        allow_reuse_address = True

    with _Server(str(socket_path), _LineHandler) as server:
        logger.info("listening on %s", socket_path)
        server.serve_forever()


def _dispatch(handler: Handler, line: bytes) -> BaseModel:
    """Decode a request line and pass it to the handler."""
    try:
        message = json.loads(line)
    except json.JSONDecodeError as exc:
        return error_response("bad_request", f"request is not valid JSON: {exc}")
    if not isinstance(message, dict):
        return error_response("bad_request", f"request must be a JSON object, got {type(message).__name__}")
    return handler(message)
