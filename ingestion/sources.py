"""Message sources: simulator JSONL files and raw Kafka topics.

Files are read in arrival order: the records of both streams are merged by
``ingest_seq``, and label files come after them (a label needs its transaction).
The Kafka source buffers across polls and releases only a contiguous
``ingest_seq`` sequence before validation and publication.
"""

from __future__ import annotations

import heapq
import json
import logging
import time
from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from fnmatch import fnmatch
from itertools import islice
from pathlib import Path
from typing import IO, Any

from ingestion.contracts import ALL_STREAMS, STREAM_CONTEXT, STREAM_LABELS, STREAM_TRANSACTIONS, STREAMS, RawMessage

logger = logging.getLogger(__name__)

# The same file names as etl/loader.py. Every label producer writes its own labels.*.jsonl.
FILE_PATTERNS: dict[str, str] = {
    STREAM_TRANSACTIONS: "transactions.raw.jsonl",
    STREAM_CONTEXT: "user.context.events.jsonl",
    STREAM_LABELS: "labels*.jsonl",
}


def _stream_of(file: Path) -> str | None:
    return next((s for s, pattern in FILE_PATTERNS.items() if fnmatch(file.name, pattern)), None)


class JsonlSource:
    """Reads simulator JSONL files (or directories of them) in arrival order."""

    def __init__(self, paths: Sequence[str | Path], *, streams: Sequence[str] = ALL_STREAMS) -> None:
        self._files: list[tuple[str, Path]] = []
        self._handles: list[IO[str]] = []
        self._iter: Iterator[RawMessage] | None = None
        for raw in paths:
            path = Path(raw)
            if not path.exists():
                raise FileNotFoundError(f"no such file or directory: {path}")
            for file in sorted(path.glob("*.jsonl")) if path.is_dir() else [path]:
                stream = _stream_of(file)
                if stream in streams:
                    self._files.append((stream, file))
                else:
                    logger.info("skipping %s", file)
        if not self._files:
            logger.warning("no ingestion stream files found in %s", [str(p) for p in paths])

    def _file_messages(self, stream: str, path: Path) -> Iterator[tuple[tuple[int, int], RawMessage]]:
        handle = path.open("r", encoding="utf-8", errors="replace")
        self._handles.append(handle)
        # Lines are written in arrival order. A line without a usable ingest_seq keeps the place of
        # the line before it, so each file stays sorted for the merge.
        seq = 0
        for lineno, line in enumerate(handle, start=1):
            text = line.strip()
            if not text:
                continue
            if stream != STREAM_LABELS:
                seq = max(seq, _ingest_seq(text))
            yield (int(stream == STREAM_LABELS), seq), RawMessage(stream, text, f"file:{path}:{lineno}")

    def iter_lines(self) -> Iterator[RawMessage]:
        """Every line as a RawMessage, in arrival order."""
        files = [self._file_messages(stream, path) for stream, path in self._files]
        for _, message in heapq.merge(*files, key=lambda item: item[0]):
            yield message

    def poll(self, max_messages: int, timeout_s: float = 0.0) -> list[RawMessage]:
        """Next chunk of messages; an empty list when exhausted."""
        if self._iter is None:
            self._iter = self.iter_lines()
        return list(islice(self._iter, max_messages))

    def commit(self) -> None:
        """No-op: files have no offsets."""

    def close(self) -> None:
        for handle in self._handles:
            handle.close()
        self._handles.clear()


def _ingest_seq(line: str) -> int:
    try:
        seq = json.loads(line).get("ingest_seq")
    except (ValueError, AttributeError, RecursionError):
        return 0
    return seq if isinstance(seq, int) and not isinstance(seq, bool) else 0


def _message_ingest_seq(payload: bytes | str | Mapping[str, Any]) -> int | None:
    """Return a positive sequence, or None when a message cannot be ordered."""
    try:
        obj = payload if isinstance(payload, Mapping) else json.loads(
            payload if isinstance(payload, str) else payload.decode("utf-8")
        )
        seq = obj.get("ingest_seq") if isinstance(obj, Mapping) else None
    except (ValueError, UnicodeDecodeError, AttributeError, TypeError, RecursionError):
        return None
    if isinstance(seq, int) and not isinstance(seq, bool) and seq > 0:
        return seq
    return None


class SequenceOrderError(RuntimeError):
    """The raw Kafka streams cannot be safely merged in ingest_seq order."""


class KafkaSource:
    """Consumes both raw topics and releases only contiguous ingest_seq order.

    Messages received ahead of the next expected sequence stay in a bounded
    buffer. Kafka offsets are committed only when that buffer is empty; a
    durable checkpoint allows already-flushed prefixes to be skipped on replay.
    """

    def __init__(
        self,
        bootstrap_servers: str,
        *,
        topics: Sequence[str] = STREAMS,
        topic_prefix: str = "",
        group_id: str = "slai-ingestion",
        checkpoint_store: Any = None,
        max_reorder_buffer: int = 10_000,
        sequence_gap_timeout: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
        consumer: Any = None,
    ) -> None:
        if checkpoint_store is None:
            raise ValueError("KafkaSource requires a durable sequence checkpoint store")
        if max_reorder_buffer < 1:
            raise ValueError("max_reorder_buffer must be >= 1")
        if sequence_gap_timeout <= 0:
            raise ValueError("sequence_gap_timeout must be positive")
        self.topic_prefix = topic_prefix
        self._checkpoint_store = checkpoint_store
        self._checkpoint_seq = checkpoint_store.load()
        self._last_released_seq = self._checkpoint_seq
        self._next_seq = self._checkpoint_seq + 1
        self._max_reorder_buffer = max_reorder_buffer
        self._sequence_gap_timeout = sequence_gap_timeout
        self._clock = clock
        self._gap_started: float | None = None
        self._buffered_count = 0
        self._pending: dict[int, list[RawMessage]] = defaultdict(list)
        self._duplicates: list[tuple[int, RawMessage]] = []
        self._blocked_unsequenced = False
        self._consumed_since_commit = False
        if consumer is None:
            from confluent_kafka import Consumer

            consumer = Consumer(
                {
                    "bootstrap.servers": bootstrap_servers,
                    "group.id": group_id,
                    "enable.auto.commit": False,
                    "auto.offset.reset": "earliest",
                    "enable.partition.eof": False,
                }
            )
        self._consumer = consumer
        self._consumer.subscribe([topic_prefix + t for t in topics])

    @property
    def has_pending(self) -> bool:
        """Whether the source is waiting on a sequence gap or malformed record."""
        return bool(self._pending) or self._blocked_unsequenced

    def poll(self, max_messages: int, timeout_s: float) -> list[RawMessage]:
        from confluent_kafka import KafkaError

        if self._blocked_unsequenced:
            raise SequenceOrderError(
                "a raw Kafka record has no usable ingest_seq; it was sent to the DLQ, "
                "but ingestion is paused because its position cannot be established"
            )

        out: list[RawMessage] = []
        unsequenced: RawMessage | None = None
        for msg in self._consumer.consume(max_messages, timeout_s):
            err = msg.error()
            if err is not None:
                if err.code() != KafkaError._PARTITION_EOF:
                    logger.warning("kafka consumer error: %s", err)
                continue
            topic = msg.topic()
            out.append(
                RawMessage(
                    stream=topic.removeprefix(self.topic_prefix),
                    payload=msg.value() if msg.value() is not None else b"",
                    source=f"kafka:{topic}/{msg.partition()}@{msg.offset()}",
                )
            )
            self._consumed_since_commit = True
            if _message_ingest_seq(out[-1].payload) is None:
                unsequenced = out[-1]

        if unsequenced is not None:
            self._blocked_unsequenced = True
            logger.error("unsequenced raw record blocks ordered ingestion: %s", unsequenced.source)
            return [unsequenced]

        for message in out:
            seq = _message_ingest_seq(message.payload)
            if seq is None:
                continue
            if seq <= self._checkpoint_seq:
                continue  # already flushed before the last durable checkpoint
            if seq < self._next_seq:
                self._duplicates.append((seq, message))
                continue
            self._pending[seq].append(message)
            self._buffered_count += 1
            if self._buffered_count > self._max_reorder_buffer:
                raise SequenceOrderError(
                    f"ingest_seq gap at {self._next_seq} exceeded the "
                    f"{self._max_reorder_buffer}-record reorder buffer"
                )

        ready: list[tuple[int, RawMessage]] = self._duplicates
        self._duplicates = []
        while self._next_seq in self._pending:
            current_seq = self._next_seq
            current = self._pending.pop(current_seq)
            self._buffered_count -= len(current)
            ready.extend((current_seq, message) for message in current)
            self._last_released_seq = current_seq
            self._next_seq += 1

        self._refresh_gap_timer()
        if self._gap_started is not None and self._clock() - self._gap_started >= self._sequence_gap_timeout:
            raise SequenceOrderError(
                f"timed out waiting for ingest_seq {self._next_seq}; "
                f"{self._buffered_count} later records are buffered and their offsets remain uncommitted"
            )
        return [message for _, message in sorted(ready, key=lambda item: item[0])]

    def _refresh_gap_timer(self) -> None:
        if self._pending and self._next_seq not in self._pending:
            if self._gap_started is None:
                self._gap_started = self._clock()
        else:
            self._gap_started = None

    def commit(self) -> None:
        """Persist the flushed sequence, then commit Kafka offsets only if no gap remains."""
        if self._last_released_seq > self._checkpoint_seq:
            self._checkpoint_store.save(self._last_released_seq)
            self._checkpoint_seq = self._last_released_seq
        if self.has_pending:
            if self._blocked_unsequenced:
                logger.warning(
                    "Kafka offsets held because a raw record has no usable ingest_seq; checkpointed through %d",
                    self._checkpoint_seq,
                )
            else:
                logger.warning(
                    "Kafka offsets held because ingest_seq %d is missing; checkpointed through %d",
                    self._next_seq,
                    self._checkpoint_seq,
                )
            return
        if not self._consumed_since_commit:
            return

        from confluent_kafka import KafkaError, KafkaException

        try:
            self._consumer.commit(asynchronous=False)
            self._consumed_since_commit = False
        except KafkaException as exc:
            if exc.args and exc.args[0].code() == KafkaError._NO_OFFSET:
                return
            raise

    def close(self) -> None:
        self._consumer.close()
        if self._blocked_unsequenced:
            raise SequenceOrderError(
                "source closed after an unsequenced record; Kafka offsets were not committed"
            )
        if self._pending:
            raise SequenceOrderError(
                f"source closed with {self._buffered_count} records waiting for ingest_seq "
                f"{self._next_seq}; Kafka offsets were not committed"
            )
