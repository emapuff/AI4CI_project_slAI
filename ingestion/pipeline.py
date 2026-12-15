"""The ingestion pipeline (T07): validate, deduplicate, normalize, route.

For each message of a ``process`` call:

1. stream not in STREAMS                -> Rejection ``unknown_stream``
2. payload not a JSON object            -> Rejection ``invalid_json``
3. schema rules fail (incl. emitted_at) -> Rejection ``schema_validation``
4. ``ingest_time = arrival_time or emitted_at or clock()`` (UTC, ms); ``payload_hash`` of the
   normalized data without ingest_time; dedup on (stream, event_id):
   new -> ValidEvent, duplicate -> dropped and counted, conflict -> Rejection ``event_id_conflict``.

Then, once per call: every event sink gets the accepted events (in the given order, skipped when
empty), then the dead-letter sink gets the rejections (skipped when empty). Sink exceptions propagate.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import datetime, timezone
from typing import Any

from ingestion.contracts import (
    FIELDS_BY_STREAM,
    STREAMS,
    BatchStats,
    DeadLetterSink,
    ErrorType,
    EventSink,
    RawMessage,
    Rejection,
    ValidEvent,
    to_json_safe,
    utc_now,
)
from ingestion.dedup import Deduplicator
from ingestion.schemas import (
    InvalidJsonError,
    ValidationError,
    best_effort_emitted_at,
    best_effort_event_id,
    json_safe_errors,
    parse_json_object,
    payload_text,
    utf8_safe,
    validate_message,
)

logger = logging.getLogger(__name__)


def compute_payload_hash(data: Mapping[str, Any]) -> str:
    """First 32 hex chars of the SHA-256 of the normalized data without ``ingest_time``.

    The serialization is pinned (later processes compare these hashes): ``to_json_safe`` datetimes,
    sorted keys, compact separators, ASCII-only JSON, UTF-8 bytes.
    """
    content = {k: v for k, v in data.items() if k != "ingest_time"}
    text = json.dumps(to_json_safe(content), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:32]


def to_utc_ms(dt: datetime) -> datetime:
    """UTC, truncated to milliseconds (a naive datetime is taken as UTC)."""
    dt = dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
    return dt.replace(microsecond=dt.microsecond // 1000 * 1000)


class IngestionPipeline:
    """Validates, deduplicates and routes raw messages to the sinks.

    One instance serves one ``run_id`` (the deduplicator keys do not include it).

    If a sink raises, the exception propagates and that batch is not added to :attr:`totals`, but its
    events are already recorded in the deduplicator: discard the pipeline and restart, so that the
    uncommitted messages are re-delivered to a fresh pipeline (warmed from PostgreSQL).
    """

    def __init__(
        self,
        event_sinks: Sequence[EventSink],
        dead_letter_sink: DeadLetterSink,
        *,
        run_id: str = "dev",
        deduplicator: Deduplicator | None = None,
        clock: Callable[[], datetime] = utc_now,
    ) -> None:
        self.event_sinks: tuple[EventSink, ...] = tuple(event_sinks)
        self.dead_letter_sink = dead_letter_sink
        self.run_id = run_id
        self.deduplicator = deduplicator if deduplicator is not None else Deduplicator()
        self._clock = clock
        self._totals = BatchStats()
        self._closed = False

    @property
    def totals(self) -> BatchStats:
        """Cumulative stats over every successful ``process`` call (a copy)."""
        t = self._totals
        return BatchStats(received=t.received, accepted=t.accepted, duplicates=t.duplicates, rejected=dict(t.rejected))

    def process(self, messages: Iterable[RawMessage]) -> BatchStats:
        """Process one batch and write it to the sinks; returns the batch stats."""
        stats = BatchStats()
        accepted: list[ValidEvent] = []
        rejected: list[Rejection] = []
        for msg in messages:
            stats.received += 1
            self._process_one(msg, stats, accepted, rejected)

        if accepted:
            for sink in self.event_sinks:
                sink.write(accepted)
        if rejected:
            self.dead_letter_sink.write(rejected)

        self._totals.add(stats)
        logger.debug(
            "batch: received=%d accepted=%d duplicates=%d rejected=%s",
            stats.received, stats.accepted, stats.duplicates, stats.rejected,
        )
        return stats

    def checkpoint(self) -> None:
        """Flush the event sinks in order, then the dead-letter sink."""
        for sink in self.event_sinks:
            sink.flush()
        self.dead_letter_sink.flush()

    def close(self) -> None:
        """Checkpoint, then close every sink (all of them, even if one fails). Idempotent."""
        if self._closed:
            return
        self._closed = True
        try:
            self.checkpoint()
        finally:
            first_error: BaseException | None = None
            for sink in (*self.event_sinks, self.dead_letter_sink):
                try:
                    sink.close()
                except Exception as exc:  # noqa: BLE001 - close the others, re-raise below
                    logger.exception("closing sink %r failed", sink)
                    first_error = first_error or exc
            t = self._totals
            logger.info(
                "pipeline closed (run_id=%s): received=%d accepted=%d duplicates=%d rejected=%s",
                self.run_id, t.received, t.accepted, t.duplicates, t.rejected,
            )
            if first_error is not None:
                raise first_error

    # ----------------------------------------------------------------------------------------------

    def _now(self) -> datetime:
        return to_utc_ms(self._clock())

    def _process_one(
        self, msg: RawMessage, stats: BatchStats, accepted: list[ValidEvent], rejected: list[Rejection]
    ) -> None:
        arrival = to_utc_ms(msg.arrival_time) if msg.arrival_time is not None else None

        if msg.stream not in STREAMS:
            try:
                record: Any = parse_json_object(msg.payload)
            except InvalidJsonError:
                record = None
            errors: list[Any] = [{
                "type": "unknown_stream",
                "msg": f"unknown stream {msg.stream!r}; expected one of {list(STREAMS)}",
            }]
            self._reject(msg, "unknown_stream", errors, arrival, record, stats, rejected)
            return

        try:
            record = parse_json_object(msg.payload)
        except InvalidJsonError as exc:
            self._reject(msg, "invalid_json", [{"type": "invalid_json", "msg": str(exc)}], arrival, None,
                         stats, rejected)
            return

        try:
            data, emitted_at = validate_message(msg.stream, record)
        except ValidationError as exc:
            self._reject(msg, "schema_validation", exc.errors(include_url=False), arrival, record, stats, rejected)
            return
        except Exception as exc:  # noqa: BLE001 - a message must never crash the pipeline
            logger.exception("unexpected error validating %s", msg.source)
            errors = [{"type": "internal_error", "msg": f"{type(exc).__name__}: {exc}"}]
            self._reject(msg, "schema_validation", errors, arrival, record, stats, rejected)
            return

        ingest_time = arrival or emitted_at or self._now()
        payload_hash = compute_payload_hash(data)
        event_id = data["event_id"]
        result, first_hash = self.deduplicator.check_with_hash(msg.stream, event_id, payload_hash, ingest_time)

        if result == "duplicate":
            stats.duplicates += 1
            return
        if result == "conflict":
            errors = [{
                "msg": f"event_id {event_id!r} was already ingested with a different payload",
                "first_payload_hash": first_hash,
                "payload_hash": payload_hash,
            }]
            self._reject(msg, "event_id_conflict", errors, ingest_time, record, stats, rejected, event_id=event_id)
            return

        full = {name: ingest_time if name == "ingest_time" else data[name] for name in FIELDS_BY_STREAM[msg.stream]}
        accepted.append(ValidEvent(
            stream=msg.stream,
            run_id=self.run_id,
            event_id=event_id,
            card_id=data["card_id"],
            data=full,
            payload_hash=payload_hash,
        ))
        stats.accepted += 1

    def _reject(
        self,
        msg: RawMessage,
        error_type: ErrorType,
        errors: Sequence[Any],
        received_at: datetime | None,
        record: Any,
        stats: BatchStats,
        rejected: list[Rejection],
        *,
        event_id: str | None = None,
    ) -> None:
        if received_at is None:
            received_at = best_effort_emitted_at(record) or self._now()
        # Every text field is UTF-8 encodable (no lone surrogates), so the dead-letter sinks can store it.
        rejection = Rejection(
            run_id=self.run_id,
            stream=utf8_safe(msg.stream),
            error_type=error_type,
            errors=json_safe_errors(errors),
            raw_payload=payload_text(msg.payload),
            source=utf8_safe(msg.source),
            received_at=received_at,
            event_id=event_id if event_id is not None else best_effort_event_id(record),
        )
        rejected.append(rejection)
        stats.rejected[error_type] = stats.rejected.get(error_type, 0) + 1
        logger.debug("rejected %s from %s: %s", error_type, msg.source, rejection.errors)
