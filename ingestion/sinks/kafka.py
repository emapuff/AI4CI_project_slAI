"""Publishes validated events to the ``*.validated`` topics (at-least-once)."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Sequence
from typing import Any

from ingestion.contracts import STREAM_LABELS, VALIDATED_TOPICS, ValidEvent, to_json_safe

logger = logging.getLogger(__name__)


class Interrupted(RuntimeError):
    """Raised when a stop was requested while a produce was being retried."""


def produce_with_retry(
    producer: Any, topic: str, *, should_stop: Callable[[], bool] | None = None, **kwargs: Any
) -> None:
    """produce(); on a full local queue, poll for delivery reports and retry.

    Raises Interrupted when ``should_stop()`` turns True while retrying.
    """
    while True:
        try:
            producer.produce(topic, **kwargs)
            return
        except BufferError:
            if should_stop is not None and should_stop():
                raise Interrupted("stop requested while the producer queue was full") from None
            producer.poll(0.1)


class MissingTopicsError(RuntimeError):
    pass


def require_topics(bootstrap_servers: str, topics: Sequence[str], admin: Any = None, timeout: float = 10.0) -> None:
    """Raise MissingTopicsError unless every topic exists on the broker.

    The broker auto-creates topics with a single partition, so missing topics are
    refused instead of being created implicitly by the first produce/subscribe.
    """
    if admin is None:
        from confluent_kafka.admin import AdminClient

        admin = AdminClient({"bootstrap.servers": bootstrap_servers})
    existing = set(admin.list_topics(timeout=timeout).topics)
    missing = [t for t in topics if t not in existing]
    if missing:
        raise MissingTopicsError(
            f"missing topics: {', '.join(missing)}; run `docker compose up -d redpanda-init` "
            "(or create them with 3 partitions)"
        )


class ValidatedTopicSink:
    """Event sink producing to ``topic_prefix + VALIDATED_TOPICS[stream]``, keyed by card_id.

    The message is the normalized record in the simulator's own layout (``stream`` plus its fields), so
    a consumer can pass it to ``etl.features.FeatureBuilder`` as it is. Labels are not published.
    At-least-once: consumers must deduplicate by event_id.
    """

    def __init__(
        self,
        bootstrap_servers: str,
        *,
        topic_prefix: str = "",
        producer: Any = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> None:
        self.topic_prefix = topic_prefix
        self._should_stop = should_stop
        if producer is None:
            from confluent_kafka import Producer

            producer = Producer({"bootstrap.servers": bootstrap_servers})
        self._producer = producer
        self._errors: list[str] = []

    def _on_delivery(self, err: Any, msg: Any) -> None:
        if err is not None:
            self._errors.append(str(err))

    def write(self, events: Sequence[ValidEvent]) -> None:
        for event in events:
            if event.stream == STREAM_LABELS:
                continue
            value = {"stream": event.stream, **to_json_safe(event.data)}
            produce_with_retry(
                self._producer,
                self.topic_prefix + VALIDATED_TOPICS[event.stream],
                should_stop=self._should_stop,
                key=event.card_id,
                value=json.dumps(value),
                on_delivery=self._on_delivery,
            )
        self._producer.poll(0)

    def flush(self) -> None:
        """Wait for delivery of everything produced; raise if any message failed."""
        remaining = self._producer.flush(60)
        errors, self._errors = self._errors, []
        if errors:
            raise RuntimeError(f"{len(errors)} validated-topic deliveries failed: {errors[0]}")
        if remaining:
            raise RuntimeError(f"{remaining} validated-topic messages not delivered within 60 s")

    def close(self) -> None:
        self.flush()
