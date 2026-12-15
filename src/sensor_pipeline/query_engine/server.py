from __future__ import annotations

import logging
from typing import Any

from pydantic import BaseModel, ValidationError

from sensor_pipeline.contracts import query, settings, transport
from sensor_pipeline.contracts.common import ListStreamsResponse, error_response
from sensor_pipeline.query_engine import client, engine
from sensor_pipeline.query_engine.analyses import REGISTRY


def _handle(message: dict[str, Any]) -> BaseModel:
    """Answer one engine request with a wire model."""
    try:
        command = query.parse_command(message)
    except (ValidationError, ValueError) as exc:
        return error_response("bad_request", str(exc))

    if isinstance(command, query.ListAnalysesCommand):
        return query.ListAnalysesResponse(analyses=[a.info() for a in REGISTRY.all()])

    if isinstance(command, query.ListStreamsCommand):
        try:
            return ListStreamsResponse(streams=client.list_streams())
        except client.ClientError as exc:
            return error_response("upstream_error", exc.message)

    try:
        return engine.run_query(command)
    except engine.EngineError as exc:
        return error_response(exc.code, exc.message)


def main() -> None:
    """Run the query engine until interrupted."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    socket_path = settings.query_socket_path()
    logging.getLogger(__name__).info("query engine serving on %s", socket_path)
    transport.serve(socket_path, _handle)


if __name__ == "__main__":
    main()
