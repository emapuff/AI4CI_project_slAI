"""The live simulator (T19): after each step it waits until every payment of that step is decided.

Decisions reach the engine only on this thread and in the order of the payments, so a run depends on
the seed and on what was decided, never on when a decision arrived.
"""

from __future__ import annotations

import json
import logging
import time
from collections import Counter
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from confluent_kafka import Consumer, TopicPartition

from closed_loop.decisions import DecisionBody, DecisionBook
from closed_loop.user_feedback import UserFeedbackSimulator
from infra.settings import Settings
from ingestion.contracts import STREAM_CONTEXT, STREAM_TRANSACTIONS, STREAMS, iso_ms
from ingestion.sinks.kafka import Interrupted, produce_with_retry
from simulator.clock import parse_utc_iso
from simulator.engine import SimulationEngine

logger = logging.getLogger(__name__)

FLUSH_SECONDS = 60.0
KAFKA_TIMEOUT = 30.0
WARNING_SECONDS = 30.0
LOG_EVERY = timedelta(minutes=10)  # simulated


class LoopError(RuntimeError):
    """The run cannot go on. Its state is only in memory, so it is lost."""


def require_new_run(settings: Settings, connection: Any, topic_prefix: str) -> None:
    """Refuse a database or raw topics that another run has used: ids and sequence numbers would collide."""
    if connection.execute("SELECT EXISTS (SELECT 1 FROM transactions_raw)").fetchone()[0]:
        raise LoopError(
            f"the database {settings.postgres_db!r} already holds payments: use a new one for every run (POSTGRES_DB)"
        )
    consumer = Consumer(
        {
            "bootstrap.servers": settings.kafka_bootstrap_servers,
            "group.id": topic_prefix + "simulate",  # required; nothing is subscribed or committed
            "broker.address.family": "v4",
        }
    )
    try:
        for stream in STREAMS:
            topic = topic_prefix + stream
            for partition in consumer.list_topics(topic, timeout=KAFKA_TIMEOUT).topics[topic].partitions:
                _, high = consumer.get_watermark_offsets(TopicPartition(topic, partition), timeout=KAFKA_TIMEOUT)
                if high > 0:
                    raise LoopError(f"the topic {topic} has been used: take a new --topic-prefix for every run")
    finally:
        consumer.close()


class LiveSimulation:
    """One run of the engine, published step by step and fed with the decisions of the book."""

    def __init__(
        self,
        engine: SimulationEngine,
        book: DecisionBook,
        producer: Any,
        *,
        topic_prefix: str,
        stall_seconds: float = 900.0,
        should_stop: Callable[[], bool] = lambda: False,
        user_feedback: UserFeedbackSimulator | None = None,
    ) -> None:
        self._engine = engine
        self._book = book
        self._producer = producer
        self._prefix = topic_prefix
        # The slowest legitimate decision (2 LLM calls with all retries) takes about 730 s.
        self._stall_seconds = stall_seconds
        self._should_stop = should_stop
        self._user_feedback = user_feedback
        self._errors: list[str] = []
        self._sent = {STREAM_TRANSACTIONS: 0, STREAM_CONTEXT: 0}  # records of each sink already published
        self._decisions: Counter[tuple[str, str]] = Counter()
        self._persisted_alerts: set[str] = set()
        self._waited = 0.0

    def run(self) -> dict[str, Path]:
        clock = self._engine.clock
        next_log = clock.now + LOG_EVERY
        while clock.has_next_step():
            self._check_stop()
            self._apply_replies(clock.now)
            self._engine.step()
            self._persist_alert_artifacts()
            self._deliver()
            if clock.now >= next_log:
                next_log += LOG_EVERY
                logger.info("simulated %s: %d payments, %.0f s waited",
                            iso_ms(clock.now), self._sent[STREAM_TRANSACTIONS], self._waited)
        self._engine.drain_delayed()
        self._deliver()
        self._flush()
        self._apply_replies(datetime.max.replace(tzinfo=timezone.utc))  # every accepted answer
        self._engine.finalize_alerts()
        self._persist_alert_artifacts()
        return self._engine.write_jsonl_sinks()

    def summary(self) -> str:
        counts = " ".join(f"{who}/{action}={n}" for (who, action), n in sorted(self._decisions.items()))
        return f"{self._sent[STREAM_TRANSACTIONS]} payments, {self._waited:.1f} s waited, decisions: {counts or 'none'}"

    def _deliver(self) -> None:
        """Publish what the engine emitted since the last call; wait for its payments and apply their decisions."""
        new = {}
        for stream, sink in ((STREAM_TRANSACTIONS, self._engine._transactions_sink),
                             (STREAM_CONTEXT, self._engine._context_sink)):
            new[stream] = sink[self._sent[stream]:]
            self._sent[stream] = len(sink)
        payments = new[STREAM_TRANSACTIONS]
        self._book.expect(payments)
        records = [(record["ingest_seq"], stream, record) for stream, part in new.items() for record in part]
        for _, stream, record in sorted(records, key=lambda r: r[0]):
            produce_with_retry(
                self._producer,
                self._prefix + stream,
                should_stop=self._should_stop,
                key=record["card_id"],
                value=json.dumps(record),  # the same bytes as `ingestion publish`
                on_delivery=self._on_delivery,
            )
        self._producer.poll(0)
        if not payments:
            return  # context events are never waited for
        self._flush()
        self._wait()
        for payment in payments:
            event_id = payment["event_id"]
            action, decided_by = self._book.decision(event_id)
            # Not clock.now: that is already the next second, and stands still after the last step.
            self._apply(event_id, action, decided_by, parse_utc_iso(payment["ingest_time"]))

    def _wait(self) -> None:
        """Until no payment is undecided; raise if that cannot happen any more."""
        started = progressed = time.monotonic()
        next_warning = started + WARNING_SECONDS
        next_rejection = started + 1.0
        waiting = self._book.undecided()
        while waiting:
            self._check_stop()
            now = time.monotonic()
            if now >= next_rejection:
                next_rejection = now + 1.0
                reason = self._book.rejected_payment()
                if reason is not None:
                    raise LoopError(f"ingestion rejected a payment ({reason})")
            if now - progressed >= self._stall_seconds:
                raise LoopError(f"no new decision for {self._stall_seconds:.0f} s; {self._stuck()}")
            if now >= next_warning:
                next_warning = now + WARNING_SECONDS
                logger.warning("still waiting; %s", self._stuck())
            time.sleep(0.002 if now - started < 0.2 else 0.05)  # agent decisions take seconds
            left = self._book.undecided()
            if len(left) < len(waiting):
                progressed = time.monotonic()
            waiting = left
        self._waited += time.monotonic() - started

    def _stuck(self) -> str:
        texts = self._book.where_stuck()
        shown = "; ".join(f"{event_id}: {text}" for event_id, text in list(texts.items())[:10])
        return f"{len(texts)} payments undecided: {shown}"

    def _apply_replies(self, now: datetime) -> None:
        for reply in self._book.due_replies(now):
            self._apply(reply.event_id, reply.action, reply.decided_by, reply.at)

    def _apply(self, event_id: str, action: str, decided_by: str, now: datetime) -> None:
        self._engine.apply_decision(event_id, action, responder=decided_by, now=now)
        self._decisions[decided_by, action] += 1
        if action == "ALERT_USER" and self._user_feedback is not None:
            alert = self._engine.pending_alert_for_feedback(event_id)
            reply = self._user_feedback.reply(
                is_fraud=alert.is_fraud,
                alert_at=alert.created_at,
                expires_at=alert.expires_at,
            )
            if reply is not None:
                reason = (
                    "simulated cardholder confirms payment"
                    if reply.action == "ALLOW"
                    else "simulated cardholder does not recognize payment"
                )
                self._book.submit(
                    reply.action,
                    DecisionBody(
                        event_id=event_id,
                        topic_prefix=self._prefix,
                        decided_by="user_reply",
                        reason=reason,
                        at=reply.at,
                    ),
                )
        self._persist_alert_artifacts()

    def _persist_alert_artifacts(self) -> None:
        labels = {
            "confirmed": ("legit", "alert_reply"),
            "cancelled": ("fraud", "alert_reply"),
            "uncertain": ("uncertain", "alert_timeout"),
        }
        for alert in self._engine.resolved_alerts():
            if alert.event_id in self._persisted_alerts or alert.resolved_at is None:
                continue
            label, source = labels[alert.outcome]
            if alert.outcome == "uncertain":
                self._book.time_out(alert.event_id, alert.resolved_at)
                self._decisions["alert_timeout", "CANCEL"] += 1
            ticket = self._engine.support_ticket_for_alert(alert.event_id)
            self._book.persist_alert_outcome(
                event_id=alert.event_id,
                card_id=alert.card_id,
                user_id=alert.user_id,
                label=label,
                label_source=source,
                label_time=alert.resolved_at,
                penalty_cost=float(ticket["penalty_eur"]) if ticket is not None else None,
            )
            self._persisted_alerts.add(alert.event_id)

    def _on_delivery(self, err: Any, msg: Any) -> None:
        if err is not None:
            self._errors.append(str(err))

    def _flush(self) -> None:
        remaining = self._producer.flush(FLUSH_SECONDS)
        if self._errors or remaining:
            raise LoopError(
                f"Kafka delivery failed: {len(self._errors)} errors {self._errors[:1]}, {remaining} messages waiting"
            )

    def _check_stop(self) -> None:
        if self._should_stop():
            raise Interrupted("stop requested: the run is lost, start a new one")
