"""PostgreSQL sinks (T06/T07): processed events, labels and the dead-letter queue.

Tables come from ``db/migrations/001_core_schema.sql`` (apply with :func:`infra.migrate.apply_migrations`).

- :class:`PostgresEventSink` inserts validated records and commits on every ``write()``. Re-delivered
  records are ignored (``ON CONFLICT DO NOTHING``), which makes at-least-once delivery idempotent.
- :class:`PostgresDeadLetterSink` inserts rejections into ``dead_letter_events``.
- :func:`load_recent_events` and :func:`load_labels` read back what is stored, to warm up the
  deduplicators after a restart.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import logging
from typing import Any

import psycopg
from psycopg import sql
from psycopg.pq import TransactionStatus

from infra.postgres import connect
from infra.settings import Settings
from ingestion.contracts import (
    FIELDS_BY_STREAM,
    STREAM_CONTEXT,
    STREAM_LABELS,
    STREAM_TRANSACTIONS,
    STREAMS,
    Rejection,
    ValidEvent,
    content_hash,
)
from ingestion.dedup import SeedEntry

logger = logging.getLogger(__name__)

TABLES: dict[str, str] = {
    STREAM_TRANSACTIONS: "transactions_raw",
    STREAM_CONTEXT: "user_context_events",
    STREAM_LABELS: "labels",
}


def _open(settings: Settings | None, connection: psycopg.Connection | None) -> tuple[psycopg.Connection, bool]:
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


def _columns(stream: str) -> sql.Composed:
    return sql.SQL(", ").join(sql.Identifier(c) for c in FIELDS_BY_STREAM[stream])


def _insert_query(stream: str) -> sql.Composed:
    # No conflict target: both unique keys (id, ingest_seq) must never stop ingestion.
    return sql.SQL("INSERT INTO {} ({}) VALUES ({}) ON CONFLICT DO NOTHING").format(
        sql.Identifier(TABLES[stream]),
        _columns(stream),
        sql.SQL(", ").join(sql.Placeholder() for _ in FIELDS_BY_STREAM[stream]),
    )


_INSERT_QUERIES: dict[str, sql.Composed] = {stream: _insert_query(stream) for stream in TABLES}


class _PostgresSink:
    def __init__(self, settings: Settings | None = None, *, connection: psycopg.Connection | None = None) -> None:
        self.connection, self._owns_connection = _open(settings, connection)

    def flush(self) -> None:
        """Nothing to do: every write() has already committed."""

    def close(self) -> None:
        """Close the connection if this sink opened it."""
        if self._owns_connection and not self.connection.closed:
            self.connection.close()


class PostgresEventSink(_PostgresSink):
    """Writes validated records to their tables, one transaction per ``write()``.

    Records already stored are skipped. Database errors propagate; the failed batch is rolled back.
    """

    def write(self, events: Sequence[ValidEvent]) -> None:
        if not events:
            return
        _require_own_transaction(self.connection)
        rows: dict[str, list[tuple[Any, ...]]] = {}
        for event in events:
            rows.setdefault(event.stream, []).append(tuple(event.data[f] for f in FIELDS_BY_STREAM[event.stream]))
        with self.connection.transaction(), self.connection.cursor() as cur:
            for stream in TABLES:  # transactions before the labels that reference them
                if stream in rows:
                    cur.executemany(_INSERT_QUERIES[stream], rows[stream])
                    skipped = len(rows[stream]) - cur.rowcount
                    if skipped:
                        logger.info("%s: %d records were already stored", TABLES[stream], skipped)

    def known_transactions(self, event_ids: set[str]) -> set[str]:
        """Which of ``event_ids`` are stored transactions."""
        with self.connection.transaction():
            cur = self.connection.execute(
                "SELECT event_id FROM transactions_raw WHERE event_id = ANY(%s)", (list(event_ids),)
            )
            return {row[0] for row in cur}


class PostgresDeadLetterSink(_PostgresSink):
    """Writes rejections to ``dead_letter_events``, committing on every ``write()``."""

    def write(self, rejections: Sequence[Rejection]) -> None:
        if not rejections:
            return
        _require_own_transaction(self.connection)
        with self.connection.transaction(), self.connection.cursor() as cur:
            cur.executemany(
                "INSERT INTO dead_letter_events (received_at, stream, reason_code, error, raw_record)"
                " VALUES (%s, %s, %s, %s, %s)",
                [(r.received_at, r.stream, r.reason_code, r.error, r.raw_record) for r in rejections],
            )


def _normalized(value: Any) -> Any:
    """A stored value as validation produced it, so that content_hash gives the same result."""
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc)
    return value


def _stored_records(conn: psycopg.Connection, stream: str, where: sql.Composable, params: Any) -> Iterator[dict]:
    fields = FIELDS_BY_STREAM[stream]
    query = sql.SQL("SELECT {} FROM {} {}").format(_columns(stream), sql.Identifier(TABLES[stream]), where)
    with conn.transaction():
        for row in conn.execute(query, params):
            yield {name: _normalized(value) for name, value in zip(fields, row)}


def load_recent_events(conn: psycopg.Connection, retention: timedelta) -> Iterator[SeedEntry]:
    """Seed entries of the stored events, per table those within ``retention`` of its latest ingest_time."""
    for stream in STREAMS:
        where = sql.SQL("WHERE ingest_time >= (SELECT max(ingest_time) FROM {}) - %s ORDER BY ingest_seq").format(
            sql.Identifier(TABLES[stream])
        )
        for data in _stored_records(conn, stream, where, (retention,)):
            yield stream, data["event_id"], content_hash(data), data["ingest_time"], data["ingest_seq"]


def load_labels(conn: psycopg.Connection) -> Iterator[SeedEntry]:
    """Seed entries of every stored label."""
    for data in _stored_records(conn, STREAM_LABELS, sql.SQL("ORDER BY label_time, label_id"), None):
        yield STREAM_LABELS, data["label_id"], content_hash(data), data["label_time"], None
