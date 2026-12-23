"""Kafka and PostgreSQL around the router (T16): ``events.validated`` in, decisions and queues out.

Per batch, in this order::

    route -> store the decisions, commit PostgreSQL -> fill the queues, wait for delivery -> commit offsets

The offsets come last, so a crash anywhere means the batch is routed again after the restart: nothing
is lost, the queues can get a message twice, and PostgreSQL keeps the first router decision.

The card state is only in memory. Every start therefore reads the topic from the beginning: records before
the committed offset only rebuild the state, the rest are routed. That gives the same features, and so
the same routes, as a run that never stopped.
"""

from __future__ import annotations

import json
import logging
import math
import time
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from typing import Any

import psycopg
from confluent_kafka import Consumer, KafkaException, Producer, TopicPartition

from infra.migrate import apply_migrations
from infra.postgres import connect
from infra.settings import Settings
from ingestion.contracts import VALIDATED_TOPIC, utc_now
from ingestion.sinks.kafka import produce_with_retry, require_topics
from ml.score import Scorer
from routing.router import AGENT_REQUESTS_TOPIC, USER_ALERTS_TOPIC, Routed, Router

logger = logging.getLogger(__name__)

BATCH_SIZE = 500
POLL_SECONDS = 1.0
KAFKA_TIMEOUT = 30.0
DELIVERY_TIMEOUT = 60.0

# One statement for the batch: with executemany, storing 500 decisions took 3 times longer.
_INSERT_DECISIONS = """
INSERT INTO decisions (decided_at, latency_ms, topic_prefix, decided_by,
                       event_id, action, route, risk_score, model_version, reason)
SELECT %s, %s, %s, 'router', *
FROM unnest(%s::text[], %s::text[], %s::text[], %s::float8[], %s::text[], %s::text[])
ON CONFLICT (event_id) WHERE decided_by = 'router' DO NOTHING
"""


class RoutingError(RuntimeError):
    """The router cannot continue without giving wrong routes or losing payments."""


class RoutingService:
    """Routes one ``events.validated`` topic. After any exception, discard it and start a new one."""

    def __init__(
        self,
        router: Router,
        consumer: Any,
        producer: Any,
        connection: Any,
        *,
        topic_prefix: str = "",
        should_stop: Callable[[], bool] = lambda: False,
    ) -> None:
        self.routes: Counter[str] = Counter()
        self.latencies_ms: Counter[int] = Counter()
        self._router = router
        self._consumer = consumer
        self._producer = producer
        self._connection = connection
        self._prefix = topic_prefix
        self._should_stop = should_stop
        self._committed: dict[int, int] = {}  # partition -> first offset that is not routed yet

    def run(self, stop_when_idle: float | None = None) -> None:
        """Route until asked to stop, or until no record came for ``stop_when_idle`` seconds."""
        self._check_database()
        self._assign_from_start()
        last_message = time.monotonic()
        while not self._should_stop():
            messages, received = self._poll()
            if messages:
                self._handle(messages, received)
                last_message = time.monotonic()
            elif stop_when_idle is not None and time.monotonic() - last_message >= stop_when_idle:
                break
        logger.info("stopped: %s", self.summary())

    def summary(self) -> str:
        counts = " ".join(f"{band}={self.routes[band]}" for band in ("low", "medium", "high"))
        return f"{counts}, p95 decision latency {self.p95_latency_ms()} ms"

    def p95_latency_ms(self) -> int | None:
        """Over the payments of this run; None before the first one."""
        rank = math.ceil(0.95 * self.latencies_ms.total())
        for latency in sorted(self.latencies_ms):
            rank -= self.latencies_ms[latency]
            if rank <= 0:
                return latency
        return None

    def _check_database(self) -> None:
        """Refuse the database of another run.

        The foreign key is not enough: runs with the same seed have the same event_ids, and then ON CONFLICT
        would drop every decision without a word.
        """
        with self._connection.transaction():  # without it, the batches would run inside this open transaction
            for holds, query in (
                ("was filled from", "SELECT topic_prefix FROM ingestion_order_checkpoints"),
                ("has the router decisions of", "SELECT DISTINCT topic_prefix FROM decisions WHERE decided_by = 'router'"),
            ):
                prefixes = [row[0] for row in self._connection.execute(query)]
                if prefixes and self._prefix not in prefixes:
                    raise RoutingError(
                        f"this database {holds} topic prefix {prefixes[0]!r}, not {self._prefix!r}: "
                        "POSTGRES_DB points to the database of another run"
                    )

    def _assign_from_start(self) -> None:
        """Read every partition from offset 0, by hand: the group only stores the offsets."""
        topic = self._prefix + VALIDATED_TOPIC
        partitions = self._consumer.list_topics(topic, timeout=KAFKA_TIMEOUT).topics[topic].partitions
        for tp in self._consumer.committed([TopicPartition(topic, p) for p in partitions], timeout=KAFKA_TIMEOUT):
            if tp.error:
                raise KafkaException(tp.error)
            low, high = self._consumer.get_watermark_offsets(tp, timeout=KAFKA_TIMEOUT)
            committed = max(tp.offset, 0)  # negative: this group has not committed anything yet
            if low > 0 or committed > high:
                raise RoutingError(
                    f"{topic}/{tp.partition} holds offsets {low} to {high} and the group is at {committed}: records "
                    "were deleted (retention, or the topic was created again), so the card history cannot be "
                    "rebuilt. Publish the run again with a new topic prefix, into a new database"
                )
            self._committed[tp.partition] = committed
        logger.info("rebuilding the card state from %d records", sum(self._committed.values()))
        self._consumer.assign([TopicPartition(topic, p, 0) for p in partitions])

    def _poll(self) -> tuple[list[Any], float]:
        """Everything that is waiting (up to BATCH_SIZE) and the moment it was received."""
        # Not consume(BATCH_SIZE, POLL_SECONDS): that waits the whole second for the batch to fill up.
        first = self._consumer.poll(POLL_SECONDS)
        received = time.perf_counter()
        if first is None:
            return [], received
        messages = [first, *self._consumer.consume(BATCH_SIZE - 1, 0)]
        for message in messages:
            if message.error():  # stopping is safe, skipping could lose a payment
                raise KafkaException(message.error())
        return messages, received

    def _handle(self, messages: Sequence[Any], received: float) -> None:
        old, new, offsets = [], [], {}
        for message in messages:
            record = json.loads(message.value())
            if message.offset() < self._committed[message.partition()]:
                old.append(record)
            else:
                new.append(record)
                offsets[message.partition()] = message.offset() + 1
        # Splitting keeps the order per card: a card has one partition, and there old comes before new.
        self._router.warm(old)
        routed = self._router.process(new)
        latency_ms = math.ceil((time.perf_counter() - received) * 1000)
        self._store(routed, latency_ms)
        self._publish(routed)
        self._commit(offsets)
        self.routes.update(r.route for r in routed)
        self.latencies_ms.update([latency_ms] * len(routed))

    def _store(self, routed: Sequence[Routed], latency_ms: int) -> None:
        rows = [
            (r.event_id, r.action, r.route, r.score, str(r.model_version), r.reason)
            for r in routed
            if r.action is not None
        ]
        if not rows:
            return
        columns = [list(column) for column in zip(*rows)]
        try:
            with self._connection.transaction():
                self._connection.execute(_INSERT_DECISIONS, [utc_now(), latency_ms, self._prefix, *columns])
        except psycopg.errors.ForeignKeyViolation as exc:
            raise RoutingError(
                f"a payment of {self._prefix + VALIDATED_TOPIC} is not in this database: POSTGRES_DB probably "
                f"points to the database of another run ({exc.diag.message_detail})"
            ) from exc

    def _publish(self, routed: Sequence[Routed]) -> None:
        errors: list[str] = []
        for r in routed:
            if r.queue is not None:
                produce_with_retry(
                    self._producer,
                    self._prefix + r.queue,
                    should_stop=self._should_stop,
                    key=r.card_id,
                    value=json.dumps(r.message),
                    on_delivery=lambda err, _: errors.append(str(err)) if err is not None else None,
                )
        remaining = self._producer.flush(DELIVERY_TIMEOUT)
        if errors or remaining:
            raise RoutingError(f"queue messages not delivered: {len(errors)} failed {errors[:1]}, {remaining} waiting")

    def _commit(self, offsets: dict[int, int]) -> None:
        """Only for routed records: committing while rebuilding would move the group backwards."""
        if not offsets:
            return
        topic = self._prefix + VALIDATED_TOPIC
        result = self._consumer.commit(
            offsets=[TopicPartition(topic, p, offset) for p, offset in offsets.items()], asynchronous=False
        )
        for tp in result:
            if tp.error:
                raise KafkaException(tp.error)


@contextmanager
def open_service(
    settings: Settings,
    *,
    topic_prefix: str = "",
    group_id: str = "slai-router",
    should_stop: Callable[[], bool] = lambda: False,
) -> Iterator[RoutingService]:
    """A service on the real topics and database, closed again at the end."""
    servers = settings.kafka_bootstrap_servers
    require_topics(servers, [topic_prefix + t for t in (VALIDATED_TOPIC, USER_ALERTS_TOPIC, AGENT_REQUESTS_TOPIC)])
    router = Router(Scorer.load())
    with connect(settings) as connection:
        apply_migrations(connection)
        # IPv4: Docker Desktop on Windows answers about 40 ms later when "localhost" is reached over IPv6.
        kafka = {"bootstrap.servers": servers, "broker.address.family": "v4"}
        consumer = Consumer(
            {
                **kafka,
                "group.id": group_id,
                "enable.auto.commit": False,
                "auto.offset.reset": "error",  # never jump over records that were deleted before we read them
            }
        )
        try:
            producer = Producer({**kafka, "enable.idempotence": True})
            yield RoutingService(
                router, consumer, producer, connection, topic_prefix=topic_prefix, should_stop=should_stop
            )
        finally:
            consumer.close()
