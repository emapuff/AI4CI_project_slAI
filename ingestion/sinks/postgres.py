"""PostgreSQL sinks (T06/T07): processed events and the dead-letter queue.

Tables come from ``db/migrations/001_core_schema.sql`` (apply with :func:`infra.migrate.apply_migrations`).

- :class:`PostgresEventSink` inserts validated events into ``transactions`` / ``context_events``
  and commits on every ``write()``. Re-delivered events are ignored (``ON CONFLICT DO NOTHING``),
  which makes at-least-once delivery idempotent.
- :class:`PostgresDeadLetterSink` inserts rejections into ``dead_letter_events``. It never fails
  on message content: NUL characters and lone surrogates are replaced with U+FFFD and the errors
  are made JSON-safe (NaN/Inf and other non-JSON values become strings) before storing them as jsonb.
- :func:`load_recent_event_hashes` reads back recent (stream, event_id, payload_hash, ingest_time)
  entries to warm up the deduplicator after a restart.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta, timezone
import json
import logging
import math
import re
from typing import Any

import psycopg
from psycopg import sql
from psycopg.pq import TransactionStatus
from psycopg.types.json import Jsonb

from infra.postgres import connect
from infra.settings import Settings
from ingestion.contracts import (
    FIELDS_BY_STREAM,
    STREAM_CONTEXT,
    STREAM_TRANSACTIONS,
    Rejection,
    ValidEvent,
)

logger = logging.getLogger(__name__)

TABLES: dict[str, str] = {STREAM_TRANSACTIONS: "transactions", STREAM_CONTEXT: "context_events"}

# Characters PostgreSQL text/jsonb cannot store (NUL) or psycopg cannot encode (lone surrogates).
_UNSAFE_CHARS = re.compile("[\x00\ud800-\udfff]")
_REPLACEMENT = "�"
# Deeper structures in Rejection.errors are stored as their string form.
_MAX_ERROR_DEPTH = 32

_DLQ_INSERT = (
    "INSERT INTO dead_letter_events"
    " (run_id, stream, received_at, error_type, errors, event_id, raw_payload, source)"
    " VALUES (%s, %s, %s, %s, %s, %s, %s, %s)"
)


def _open(
    settings: Settings | None, connection: psycopg.Connection | None
) -> tuple[psycopg.Connection, bool]:
    """The connection to use and whether the sink owns it (opened it, so closes it)."""
    if connection is not None:
        if settings is not None:
            raise ValueError("pass either settings or connection, not both")
        return connection, False
    return connect(settings), True


def _require_own_transaction(conn: psycopg.Connection) -> None:
    """write() commits via conn.transaction(); inside an open transaction that is only a savepoint."""
    if not conn.autocommit and conn.info.transaction_status != TransactionStatus.IDLE:
        raise RuntimeError("connection has an open transaction; give the sink its own connection")


def _insert_query(stream: str) -> sql.Composed:
    columns = ("run_id", *FIELDS_BY_STREAM[stream], "payload_hash")
    query = sql.SQL(
        "INSERT INTO {table} ({columns}) VALUES ({values}) ON CONFLICT (run_id, event_id) DO NOTHING"
    )
    return query.format(
        table=sql.Identifier(TABLES[stream]),
        columns=sql.SQL(", ").join(sql.Identifier(c) for c in columns),
        values=sql.SQL(", ").join(sql.Placeholder() for _ in columns),
    )


_INSERT_QUERIES: dict[str, sql.Composed] = {stream: _insert_query(stream) for stream in TABLES}


class PostgresEventSink:
    """Writes validated events to ``transactions`` and ``context_events``.

    ``write()`` inserts and commits immediately (one transaction per call), so ``flush()`` has
    nothing to do. Events already stored for the same (run_id, event_id) are skipped silently.
    Database errors propagate; the failed batch is rolled back as a whole.
    """

    def __init__(
        self, settings: Settings | None = None, *, connection: psycopg.Connection | None = None
    ) -> None:
        self.connection, self._owns_connection = _open(settings, connection)

    def write(self, events: Sequence[ValidEvent]) -> None:
        if not events:
            return
        _require_own_transaction(self.connection)
        rows_by_stream: dict[str, list[tuple[Any, ...]]] = {}
        for event in events:
            if event.stream not in TABLES:
                raise ValueError(f"no PostgreSQL table for stream {event.stream!r}")
            fields = FIELDS_BY_STREAM[event.stream]
            rows_by_stream.setdefault(event.stream, []).append(
                (event.run_id, *(event.data[f] for f in fields), event.payload_hash)
            )
        with self.connection.transaction(), self.connection.cursor() as cur:
            for stream, rows in rows_by_stream.items():
                cur.executemany(_INSERT_QUERIES[stream], rows)
        logger.debug("stored %d events in PostgreSQL", len(events))

    def flush(self) -> None:
        """Nothing to do: every write() has already committed."""

    def close(self) -> None:
        """Close the connection if this sink opened it."""
        if self._owns_connection and not self.connection.closed:
            self.connection.close()


class PostgresDeadLetterSink:
    """Writes rejections to ``dead_letter_events``, committing on every ``write()``.

    Never fails on message content: text columns get NUL and lone surrogates replaced with
    U+FFFD, and ``errors`` is made JSON-safe before it is stored as jsonb.
    """

    def __init__(
        self, settings: Settings | None = None, *, connection: psycopg.Connection | None = None
    ) -> None:
        self.connection, self._owns_connection = _open(settings, connection)

    def write(self, rejections: Sequence[Rejection]) -> None:
        if not rejections:
            return
        _require_own_transaction(self.connection)
        rows = [
            (
                _clean_text(r.run_id),
                _clean_text(r.stream),
                r.received_at,
                r.error_type,
                Jsonb(_safe_errors(r.errors), dumps=_dumps_strict),
                None if r.event_id is None else _clean_text(r.event_id),
                _clean_text(r.raw_payload),
                _clean_text(r.source),
            )
            for r in rejections
        ]
        with self.connection.transaction(), self.connection.cursor() as cur:
            cur.executemany(_DLQ_INSERT, rows)
        logger.debug("stored %d rejections in dead_letter_events", len(rows))

    def flush(self) -> None:
        """Nothing to do: every write() has already committed."""

    def close(self) -> None:
        """Close the connection if this sink opened it."""
        if self._owns_connection and not self.connection.closed:
            self.connection.close()


def load_recent_event_hashes(
    conn: psycopg.Connection, run_id: str, retention: timedelta
) -> list[tuple[str, str, str, datetime]]:
    """(stream, event_id, payload_hash, ingest_time) of the run's recent events, oldest first.

    "Recent" is per table: ingest_time >= (latest ingest_time of that table for the run) - retention.
    Used to seed :class:`ingestion.dedup.Deduplicator` on startup. ingest_time is tz-aware UTC.
    """
    parts = [
        sql.SQL(
            "SELECT {stream}::text AS stream, event_id, payload_hash, ingest_time FROM {table}"
            " WHERE run_id = %(run_id)s AND ingest_time >="
            " (SELECT max(ingest_time) FROM {table} WHERE run_id = %(run_id)s) - %(retention)s::interval"
        ).format(stream=sql.Literal(stream), table=sql.Identifier(table))
        for stream, table in TABLES.items()
    ]
    query = sql.SQL(" UNION ALL ").join(parts) + sql.SQL(" ORDER BY ingest_time, stream, event_id")
    with conn.transaction():
        rows = conn.execute(query, {"run_id": run_id, "retention": retention}).fetchall()
    return [
        (stream, event_id, payload_hash, ts.astimezone(timezone.utc))
        for stream, event_id, payload_hash, ts in rows
    ]


def _clean_text(value: object) -> str:
    """Text PostgreSQL can store: NUL and lone surrogates replaced with U+FFFD."""
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    elif not isinstance(value, str):
        value = _safe_str(value)
    return _UNSAFE_CHARS.sub(_REPLACEMENT, value)


def _safe_str(value: object) -> str:
    try:
        return str(value)
    except Exception:  # noqa: BLE001 - a broken __str__ must not lose the rejection
        return f"<unprintable {type(value).__name__}>"


def _json_safe(value: Any, depth: int = 0) -> Any:
    """A copy of value that json.dumps(allow_nan=False) accepts and jsonb can store."""
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        if value.bit_length() < 63:
            return int(value)
        return f"<int with {value.bit_length()} bits>"
    if isinstance(value, float):
        return float(value) if math.isfinite(value) else str(value)
    if isinstance(value, str):
        return _clean_text(value)
    if depth >= _MAX_ERROR_DEPTH:
        return _clean_text(value)
    if isinstance(value, Mapping):
        return {_clean_text(k): _json_safe(v, depth + 1) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v, depth + 1) for v in value]
    return _clean_text(value)


def _safe_errors(errors: Any) -> Any:
    """JSON-safe errors; falls back to a placeholder so the DLQ never fails on content."""
    try:
        safe = _json_safe(errors)
        _dumps_strict(safe)
        return safe
    except Exception:  # noqa: BLE001 - never fail on content
        return [{"msg": "errors not serializable", "repr": _clean_text(_safe_repr(errors))}]


def _safe_repr(value: object) -> str:
    try:
        return repr(value)[:500]
    except Exception:  # noqa: BLE001
        return f"<unprintable {type(value).__name__}>"


def _dumps_strict(obj: Any) -> str:
    return json.dumps(obj, allow_nan=False)
