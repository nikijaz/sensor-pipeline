from __future__ import annotations

import json
import logging
import threading
from typing import Any

from pydantic import BaseModel, ValidationError

from sensor_pipeline.contracts import ingest, settings, transport
from sensor_pipeline.contracts.common import ListStreamsResponse, StreamEntry, error_response
from sensor_pipeline.data_access import generator, store


def _handle(message: dict[str, Any]) -> BaseModel:
    """Answer one ingest request with a wire model."""
    try:
        command = ingest.parse_command(message)
    except (ValidationError, ValueError) as exc:
        return error_response("bad_request", str(exc))

    db_path = settings.db_path()
    if isinstance(command, ingest.FetchCommand):
        points = store.fetch(db_path, command.params.since, command.params.until)
        return ingest.FetchResponse(points=points)
    if isinstance(command, ingest.ListStreamsCommand):
        entries = [StreamEntry(name=name, attrs=json.loads(attrs)) for name, attrs in store.stream_catalog(db_path)]
        return ListStreamsResponse(streams=entries)
    return error_response("internal", f"unhandled command: {type(command).__name__}")


def main() -> None:
    """Run the data access layer until interrupted."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    db_path = settings.db_path()
    store.init_db(db_path)
    store.register_streams(db_path, generator.catalog_entries())
    generator.ensure_history(db_path)

    threading.Thread(
        target=generator.accumulate_forever,
        args=(db_path,),
        name="generator",
        daemon=True,
    ).start()

    socket_path = settings.ingest_socket_path()
    logging.getLogger(__name__).info("data access layer serving on %s", socket_path)
    transport.serve(socket_path, _handle)


if __name__ == "__main__":
    main()
