"""The ingestion pipeline (T07): validate, deduplicate, normalize, route.

Per ``process`` call:

1. Transactions and context events are validated and deduplicated. ``ingest_time`` and ``ingest_seq``
   are kept exactly as the simulator stamped them (docs/WEEK2_CONTRACTS.md section 2).
2. The accepted ones go to every event sink, in the given order.
3. Labels follow, because a label must point to a known transaction, possibly one of this batch.
4. The rejections go to the dead-letter sink. Sink exceptions propagate.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Sequence
from datetime import datetime, timedelta
from typing import Any

from ingestion.contracts import (
    ALL_STREAMS,
    ID_FIELD,
    STREAM_LABELS,
    STREAM_TRANSACTIONS,
    BatchStats,
    DeadLetterSink,
    EventSink,
    RawMessage,
    ReasonCode,
    Rejection,
    ValidEvent,
    content_hash,
    utc_now,
)
from ingestion.dedup import Deduplicator
from ingestion.schemas import (
    InvalidJsonError,
    ValidationError,
    describe_errors,
    parse_json_object,
    storable_text,
    validate,
)

logger = logging.getLogger(__name__)

# Labels arrive up to 30 days after the payment, so the events' retention window does not fit them.
LABEL_RETENTION = timedelta(days=3650)


class IngestionPipeline:
    """Validates, deduplicates and routes raw messages to the sinks. One instance serves one run.

    ``known_transactions`` returns which of the given event_ids are stored transactions (used for
    labels). The default only knows the transactions this pipeline has seen.

    If a sink raises, the exception propagates and that batch is not added to :attr:`totals`, but its
    events are already recorded in the deduplicator: discard the pipeline and restart, so that the
    uncommitted messages are re-delivered to a fresh pipeline (warmed from PostgreSQL).
    """

    def __init__(
        self,
        event_sinks: Sequence[EventSink],
        dead_letter_sink: DeadLetterSink,
        *,
        deduplicator: Deduplicator | None = None,
        label_deduplicator: Deduplicator | None = None,
        known_transactions: Callable[[set[str]], set[str]] | None = None,
        clock: Callable[[], datetime] = utc_now,
    ) -> None:
        self.event_sinks: tuple[EventSink, ...] = tuple(event_sinks)
        self.dead_letter_sink = dead_letter_sink
        # "is not None": an empty Deduplicator is falsy
        self.deduplicator = deduplicator if deduplicator is not None else Deduplicator()
        self.label_deduplicator = (
            label_deduplicator if label_deduplicator is not None else Deduplicator(retention=LABEL_RETENTION)
        )
        self._known_transactions = known_transactions or self._seen_transactions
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
        events: list[ValidEvent] = []
        labels: list[tuple[RawMessage, dict[str, Any]]] = []
        rejected: list[Rejection] = []
        for msg in messages:
            stats.received += 1
            data = self._validated(msg, stats, rejected)
            if data is None:
                continue
            if msg.stream == STREAM_LABELS:
                labels.append((msg, data))
            else:
                self._deduplicate(msg, data, stats, events, rejected)
        self._write(events)

        if labels:
            accepted: list[ValidEvent] = []
            known = self._known_transactions({data["event_id"] for _, data in labels})
            for msg, data in labels:
                if data["event_id"] in known:
                    self._deduplicate(msg, data, stats, accepted, rejected)
                else:
                    error = f"event_id: {data['event_id']} is not a known transaction"
                    self._reject(msg, "bad_value", error, stats, rejected)
            self._write(accepted)

        if rejected:
            self.dead_letter_sink.write(rejected)
        self._totals.add(stats)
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
            if first_error is not None:
                raise first_error

    # ----------------------------------------------------------------------------------------------

    def _write(self, events: list[ValidEvent]) -> None:
        if events:
            for sink in self.event_sinks:
                sink.write(events)

    def _seen_transactions(self, event_ids: set[str]) -> set[str]:
        return {i for i in event_ids if (STREAM_TRANSACTIONS, i) in self.deduplicator}

    def _validated(self, msg: RawMessage, stats: BatchStats, rejected: list[Rejection]) -> dict[str, Any] | None:
        """The normalized record, or None after rejecting the message."""
        if msg.stream not in ALL_STREAMS:
            self._reject(msg, "bad_value", f"stream: must be one of {', '.join(ALL_STREAMS)}", stats, rejected)
            return None
        try:
            return validate(msg.stream, parse_json_object(msg.payload))
        except InvalidJsonError as exc:
            self._reject(msg, "bad_type", str(exc), stats, rejected)
        except ValidationError as exc:
            self._reject(msg, *describe_errors(exc), stats, rejected)
        except Exception as exc:  # noqa: BLE001 - a message must never crash the pipeline
            logger.exception("unexpected error validating %s", msg.source)
            self._reject(msg, "bad_value", f"internal error: {type(exc).__name__}", stats, rejected)
        return None

    def _deduplicate(
        self,
        msg: RawMessage,
        data: dict[str, Any],
        stats: BatchStats,
        accepted: list[ValidEvent],
        rejected: list[Rejection],
    ) -> None:
        id_field = ID_FIELD[msg.stream]
        record_id = data[id_field]
        if msg.stream == STREAM_LABELS:
            dedup, seen_at, seq = self.label_deduplicator, data["label_time"], None
        else:
            dedup, seen_at, seq = self.deduplicator, data["ingest_time"], data["ingest_seq"]

        result = dedup.check(msg.stream, record_id, content_hash(data), seen_at, seq)
        if result == "new":
            accepted.append(ValidEvent(msg.stream, record_id, data["card_id"], data))
            stats.accepted += 1
        elif result == "duplicate":
            stats.duplicates += 1
        elif result == "conflict":
            error = f"{id_field}: {record_id} already arrived with different content"
            self._reject(msg, "duplicate_conflict", error, stats, rejected)
        else:  # seq_taken
            error = (
                f"ingest_seq: {seq} already belongs to {dedup.seq_owner(seq)}; "
                "another simulation run needs its own database"
            )
            self._reject(msg, "bad_value", error, stats, rejected)

    def _reject(
        self, msg: RawMessage, reason: ReasonCode, error: str, stats: BatchStats, rejected: list[Rejection]
    ) -> None:
        # Every text is storable (valid UTF-8, no NUL), so the dead-letter sink cannot fail on content.
        rejected.append(Rejection(
            received_at=self._clock(),
            stream=storable_text(msg.stream),
            reason_code=reason,
            error=storable_text(error),
            raw_record=storable_text(msg.payload),
        ))
        stats.rejected[reason] = stats.rejected.get(reason, 0) + 1
        logger.debug("rejected %a (%s): %a", msg.source, reason, error)
