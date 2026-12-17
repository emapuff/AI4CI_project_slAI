"""Durable per-topic-prefix sequence checkpoints for the Kafka stream merger.

The database stores the highest contiguous ``ingest_seq`` whose sinks were
flushed. A PostgreSQL advisory lock ensures only one merger owns a run prefix
at a time; Kafka offsets are committed after this checkpoint is saved.
"""

from __future__ import annotations

import hashlib

import psycopg

from infra.postgres import connect
from infra.settings import Settings


class OrderCheckpointError(RuntimeError):
    """The sequence checkpoint cannot be loaded or safely owned."""


class PostgresOrderCheckpoint:
    """Checkpoint store and single-merger lease for one topic prefix."""

    def __init__(
        self, settings: Settings, topic_prefix: str, consumer_group: str, *, resume: bool = False
    ) -> None:
        self.topic_prefix = topic_prefix
        self.consumer_group = consumer_group
        try:
            self._connection = connect(settings, autocommit=True)
        except psycopg.Error as exc:
            raise OrderCheckpointError(f"could not connect to sequence checkpoint store: {exc}") from exc
        digest = hashlib.sha256(topic_prefix.encode("utf-8")).digest()[:8]
        self._lock_key = int.from_bytes(digest, byteorder="big", signed=True)
        try:
            acquired = self._connection.execute(
                "SELECT pg_try_advisory_lock(%s)", (self._lock_key,)
            ).fetchone()[0]
            if not acquired:
                raise OrderCheckpointError(
                    f"another ingestion merger already owns topic prefix {topic_prefix!r}"
                )
            if resume:
                exists = self._connection.execute(
                    "SELECT 1 FROM ingestion_order_checkpoints WHERE topic_prefix = %s",
                    (topic_prefix,),
                ).fetchone()
                if exists is None:
                    raise OrderCheckpointError(
                        f"no checkpoint exists for topic prefix {topic_prefix!r} to resume"
                    )
            else:
                created = self._connection.execute(
                    """
                    INSERT INTO ingestion_order_checkpoints (topic_prefix, consumer_group, last_ingest_seq)
                    VALUES (%s, %s, 0)
                    ON CONFLICT (topic_prefix) DO NOTHING
                    RETURNING topic_prefix
                    """,
                    (topic_prefix, consumer_group),
                ).fetchone()
                if created is None:
                    raise OrderCheckpointError(
                        f"checkpoint already exists for topic prefix {topic_prefix!r}; "
                        "use --resume for the same simulation run or choose a fresh prefix"
                    )
        except psycopg.Error as exc:
            self._connection.close()
            raise OrderCheckpointError(f"could not acquire sequence checkpoint: {exc}") from exc
        except Exception:
            self._connection.close()
            raise

    def load(self) -> int:
        """Return the last sink-flushed sequence for this topic prefix."""
        try:
            row = self._connection.execute(
                "SELECT last_ingest_seq FROM ingestion_order_checkpoints WHERE topic_prefix = %s",
                (self.topic_prefix,),
            ).fetchone()
            if row is None:
                raise OrderCheckpointError(
                    f"missing sequence checkpoint for topic prefix {self.topic_prefix!r}"
                )
            return int(row[0])
        except psycopg.Error as exc:
            raise OrderCheckpointError(f"could not load sequence checkpoint: {exc}") from exc

    def save(self, last_ingest_seq: int) -> None:
        """Persist a nondecreasing sequence after all sinks have flushed."""
        try:
            self._connection.execute(
                """
                UPDATE ingestion_order_checkpoints
                SET last_ingest_seq = %s, consumer_group = %s, updated_at = now()
                WHERE topic_prefix = %s AND last_ingest_seq <= %s
                """,
                (last_ingest_seq, self.consumer_group, self.topic_prefix, last_ingest_seq),
            )
            row = self._connection.execute(
                "SELECT last_ingest_seq FROM ingestion_order_checkpoints WHERE topic_prefix = %s",
                (self.topic_prefix,),
            ).fetchone()
            if row is None or int(row[0]) != last_ingest_seq:
                raise OrderCheckpointError(
                    f"sequence checkpoint for {self.topic_prefix!r} regressed or disappeared"
                )
        except psycopg.Error as exc:
            raise OrderCheckpointError(f"could not save sequence checkpoint: {exc}") from exc

    def close(self) -> None:
        """Release the merger lease by closing its PostgreSQL session."""
        if not self._connection.closed:
            self._connection.close()
