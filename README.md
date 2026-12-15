# sensor-pipeline

Three layers as separate processes: data access, query engine, Streamlit UI, talking over Unix sockets.

## Start

From the repo root, one terminal per process, in this order:

```bash
uv sync
uv run ingest
uv run query
uv run ui
```

Ingest owns the SQLite store and builds `data/` on first start, so a fresh clone needs nothing else. The sockets are `data/ingest.sock` and `data/query.sock`, the UI prints the URL it listens on. Paths are relative to the working directory, override them with `INGEST_DB`, `INGEST_SOCKET`, `QUERY_SOCKET`.

## Lint

```bash
uv run ruff check .
uv run ruff format .
uv run ty check
```
