"""Message sources: simulator JSONL files and Kafka topics.

Files are read in arrival order: the records of both streams are merged by
``ingest_seq``, and label files come after them (a label needs its transaction).
"""

from __future__ import annotations

import heapq
import json
import logging
from collections.abc import Iterator, Sequence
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
    return seq if isinstance(seq, int) else 0


class KafkaSource:
    """Consumes the raw topics with manual offset commits."""

    def __init__(
        self,
        bootstrap_servers: str,
        *,
        topics: Sequence[str] = STREAMS,
        topic_prefix: str = "",
        group_id: str = "slai-ingestion",
        consumer: Any = None,
    ) -> None:
        self.topic_prefix = topic_prefix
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

    def poll(self, max_messages: int, timeout_s: float) -> list[RawMessage]:
        from confluent_kafka import KafkaError

        out: list[RawMessage] = []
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
        return out

    def commit(self) -> None:
        """Synchronously commit the consumed positions."""
        from confluent_kafka import KafkaError, KafkaException

        try:
            self._consumer.commit(asynchronous=False)
        except KafkaException as exc:
            if exc.args and exc.args[0].code() == KafkaError._NO_OFFSET:
                return
            raise

    def close(self) -> None:
        self._consumer.close()
