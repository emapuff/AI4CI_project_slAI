"""Check that the local infrastructure is reachable.

Run from the repo root after ``docker compose up -d``::

    python -m infra.check

Exits with status 1 if any check fails.
"""

from __future__ import annotations

from collections.abc import Callable
import socket

from infra import lake
from infra.postgres import server_info
from infra.settings import Settings, load_settings

_HEALTHCHECK_STREAM = "_healthcheck"


def check_postgres(settings: Settings) -> str:
    info = server_info(settings)
    return (
        f"{settings.postgres_host}:{settings.postgres_port}/{info['database']}, "
        f"PostgreSQL {info['server_version']}, timezone {info['timezone']}"
    )


def check_broker(settings: Settings) -> str:
    first = settings.kafka_bootstrap_servers.split(",")[0].strip()
    host, _, port = first.rpartition(":")
    with socket.create_connection((host, int(port)), timeout=3):
        pass
    return f"{first} accepts connections (topics: docker compose logs redpanda-init)"


def check_lake(settings: Settings) -> str:
    records = [
        {"event_id": "hc_1", "ingest_time": "2026-12-14T00:00:00.000Z", "value": 1},
        {"event_id": "hc_2", "ingest_time": "2026-12-15T00:00:00.000Z", "value": 2},
    ]
    try:
        lake.write_records(_HEALTHCHECK_STREAM, records, lake_uri=settings.lake_uri)
        table = lake.read_stream(_HEALTHCHECK_STREAM, lake_uri=settings.lake_uri)
    finally:
        lake.delete_stream(_HEALTHCHECK_STREAM, lake_uri=settings.lake_uri)
    if table.num_rows != len(records):
        raise RuntimeError(f"wrote {len(records)} rows, read back {table.num_rows}")
    _, root = lake.resolve_lake(settings.lake_uri)
    return f"{root} (wrote and read back {table.num_rows} rows)"


def main() -> int:
    settings = load_settings()
    checks: list[tuple[str, Callable[[Settings], str]]] = [
        ("postgres", check_postgres),
        ("broker", check_broker),
        ("parquet lake", check_lake),
    ]
    failed = False
    for name, check in checks:
        try:
            print(f"[ok]   {name}: {check(settings)}")
        except Exception as exc:  # report every failure, not just the first
            failed = True
            print(f"[FAIL] {name}: {type(exc).__name__}: {exc}")
    if failed:
        print("\nIs the stack running? Try: docker compose up -d && docker compose ps")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
