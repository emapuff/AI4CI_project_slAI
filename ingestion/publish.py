"""Dev tool: replay simulator JSONL into the raw Kafka topics."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from ingestion.contracts import STREAMS
from ingestion.sinks.kafka import produce_with_retry
from ingestion.sources import JsonlSource

logger = logging.getLogger(__name__)


def publish_jsonl(
    paths: Sequence[str | Path],
    bootstrap_servers: str,
    *,
    topic_prefix: str = "",
    producer: Any = None,
    should_stop: Callable[[], bool] | None = None,
) -> dict[str, int]:
    """Publish the lines of both live streams to ``topic_prefix + stream`` in arrival order.

    Key = card_id (None if unparsable), value = the original line. Returns counts per topic.
    The Kafka timestamp stays the wall clock: with simulated times the broker's retention
    could delete the messages at once. The simulated arrival is in the record itself.
    """
    if producer is None:
        from confluent_kafka import Producer

        producer = Producer({"bootstrap.servers": bootstrap_servers})
    errors: list[str] = []

    def on_delivery(err: Any, msg: Any) -> None:
        if err is not None:
            errors.append(str(err))

    counts: dict[str, int] = {}
    source = JsonlSource(paths, streams=STREAMS)
    try:
        for message in source.iter_lines():
            line = message.payload if isinstance(message.payload, str) else str(message.payload)
            try:
                obj = json.loads(line)
                card_id = obj.get("card_id") if isinstance(obj, dict) else None
            except ValueError:
                card_id = None
            kwargs: dict[str, Any] = {"value": line, "on_delivery": on_delivery}
            if isinstance(card_id, str):
                kwargs["key"] = card_id
            topic = topic_prefix + message.stream
            produce_with_retry(producer, topic, should_stop=should_stop, **kwargs)
            counts[topic] = counts.get(topic, 0) + 1
    finally:
        source.close()
    remaining = producer.flush(60)
    if errors:
        raise RuntimeError(f"{len(errors)} deliveries failed: {errors[0]}")
    if remaining:
        raise RuntimeError(f"{remaining} messages not delivered within 60 s")
    return counts
