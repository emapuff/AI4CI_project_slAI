"""Message sources: simulator JSONL files and Kafka topics.

JSONL files carry no arrival timestamps, so the simulated arrival time of each
line is estimated: the record's ``emitted_at`` if present, else the running
maximum of ``event_time`` over the file so far (lines are written in arrival
order, and normal records arrive at their event time). Lines of several files
are merged by that estimate, so the streams interleave as they arrived.
"""

from __future__ import annotations

import heapq
import json
import logging
from collections.abc import Iterator, Sequence
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path
from typing import IO, Any

from ingestion.contracts import STREAMS, RawMessage

logger = logging.getLogger(__name__)

_MIN_TIME = datetime.min.replace(tzinfo=timezone.utc)


def _parse_time(value: Any) -> datetime | None:
    """Parse an ISO 8601 string with timezone to UTC; None when not possible."""
    if not isinstance(value, str):
        return None
    try:
        dt = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        return None
    return dt.astimezone(timezone.utc)


class JsonlSource:
    """Reads simulator JSONL files (or directories of them) in estimated arrival order."""

    def __init__(self, paths: Sequence[str | Path], *, wall_clock: bool = False) -> None:
        self.wall_clock = wall_clock
        self._files: list[tuple[str, Path]] = []
        self._handles: list[IO[str]] = []
        self._iter: Iterator[RawMessage] | None = None
        for raw in paths:
            path = Path(raw)
            if not path.exists():
                raise FileNotFoundError(f"no such file or directory: {path}")
            candidates = sorted(path.glob("*.jsonl")) if path.is_dir() else [path]
            for file in candidates:
                stream = file.name[: -len(".jsonl")] if file.name.endswith(".jsonl") else file.name
                if stream not in STREAMS:
                    logger.info("skipping %s: %r is not an ingestion stream", file, stream)
                    continue
                self._files.append((stream, file))
        if not self._files:
            logger.warning("no ingestion stream files found in %s", [str(p) for p in paths])

    def _file_messages(self, stream: str, path: Path) -> Iterator[tuple[datetime, RawMessage]]:
        handle = path.open("r", encoding="utf-8", errors="replace")
        self._handles.append(handle)
        running_max: datetime | None = None
        for lineno, line in enumerate(handle, start=1):
            text = line.strip()
            if not text:
                continue
            emitted: datetime | None = None
            try:
                obj = json.loads(text)
            except ValueError:
                obj = None
            if isinstance(obj, dict):
                event_time = _parse_time(obj.get("event_time"))
                if event_time is not None and (running_max is None or event_time > running_max):
                    running_max = event_time
                emitted = _parse_time(obj.get("emitted_at"))
            estimate = emitted or running_max
            message = RawMessage(
                stream=stream,
                payload=text,
                source=f"file:{path}:{lineno}",
                arrival_time=None if self.wall_clock else estimate,
            )
            yield (estimate or _MIN_TIME), message

    def _merged(self) -> Iterator[RawMessage]:
        streams = [self._file_messages(stream, path) for stream, path in self._files]
        for _, message in heapq.merge(*streams, key=lambda item: item[0]):
            yield message

    def iter_lines(self) -> Iterator[RawMessage]:
        """Yield every line as a RawMessage in estimated arrival order."""
        return self._merged()

    def poll(self, max_messages: int, timeout_s: float = 0.0) -> list[RawMessage]:
        """Next chunk of messages; an empty list when exhausted."""
        if self._iter is None:
            self._iter = self._merged()
        return list(islice(self._iter, max_messages))

    def commit(self) -> None:
        """No-op: files have no offsets."""

    def close(self) -> None:
        for handle in self._handles:
            handle.close()
        self._handles.clear()
        self._iter = None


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
            stream = topic[len(self.topic_prefix):] if topic.startswith(self.topic_prefix) else topic
            arrival: datetime | None = None
            ts_type, ts = msg.timestamp()
            if ts_type != 0 and ts is not None and ts >= 0:
                arrival = datetime.fromtimestamp(ts / 1000, tz=timezone.utc)
            out.append(
                RawMessage(
                    stream=stream,
                    payload=msg.value() if msg.value() is not None else b"",
                    source=f"kafka:{topic}/{msg.partition()}@{msg.offset()}",
                    arrival_time=arrival,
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
