"""Types shared by every part of the ingestion service.

Flow::

    Source.poll() -> RawMessage -> IngestionPipeline.process()
        valid      -> ValidEvent -> EventSink.write()       (PostgreSQL, Parquet, validated topics)
        duplicate  -> dropped, counted
        invalid    -> Rejection  -> DeadLetterSink.write()  (PostgreSQL dead_letter_events)

    IngestionPipeline.checkpoint() flushes every sink; only then does the caller
    call Source.commit(). A crash before that re-delivers the messages
    (at-least-once), and deduplication plus ON CONFLICT DO NOTHING absorb them.

Field names, rules, table names and dead-letter reason codes follow
docs/WEEK2_CONTRACTS.md sections 2, 3 and 6.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal, Protocol

STREAM_TRANSACTIONS = "transactions.raw"
STREAM_CONTEXT = "user.context.events"
STREAM_LABELS = "labels"

# The two live streams (Kafka topics of the same name).
STREAMS: tuple[str, ...] = (STREAM_TRANSACTIONS, STREAM_CONTEXT)
# Everything ingestion accepts. Labels arrive later, as files (labels*.jsonl).
ALL_STREAMS: tuple[str, ...] = (*STREAMS, STREAM_LABELS)

# Validated, normalized events for the online stream processor (T09), keyed by card_id.
VALIDATED_TOPICS: dict[str, str] = {
    STREAM_TRANSACTIONS: "transactions.validated",
    STREAM_CONTEXT: "user.context.events.validated",
}

# Keys of ValidEvent.data, in storage column order.
FIELDS_BY_STREAM: dict[str, tuple[str, ...]] = {
    STREAM_TRANSACTIONS: (
        "event_id",
        "event_time",
        "ingest_time",
        "ingest_seq",
        "user_id",
        "card_id",
        "card_type",
        "amount",
        "currency",
        "channel",
        "merchant_category",
        "merchant_id",
        "billing_country",
        "shipping_country",
        "ip_country",
        "device_hash",
        "email_domain",
    ),
    STREAM_CONTEXT: (
        "event_id",
        "event_time",
        "ingest_time",
        "ingest_seq",
        "user_id",
        "card_id",
        "event_type",
        "vpn_proxy",
        "vpn_proxy_source",
        "new_device",
        "device_first_seen",
        "login_anomaly",
    ),
    STREAM_LABELS: ("label_id", "event_id", "card_id", "label", "label_source", "label_time"),
}
# The field that identifies a record of each stream.
ID_FIELD: dict[str, str] = {
    STREAM_TRANSACTIONS: "event_id",
    STREAM_CONTEXT: "event_id",
    STREAM_LABELS: "label_id",
}

ReasonCode = Literal["missing_field", "bad_type", "bad_value", "event_after_ingest", "duplicate_conflict"]
REASON_CODES: tuple[ReasonCode, ...] = (
    "missing_field",
    "bad_type",
    "bad_value",
    "event_after_ingest",
    "duplicate_conflict",
)


@dataclass(frozen=True)
class RawMessage:
    """One message as it arrived, before any validation."""

    stream: str
    """Stream it arrived on: one of ALL_STREAMS, or anything else (then rejected)."""
    payload: bytes | str | Mapping[str, Any]
    """JSON text (bytes or str) or an already-parsed mapping."""
    source: str
    """Where it came from, for the logs: "kafka:<topic>/<partition>@<offset>", "file:<path>:<line>"."""


@dataclass(frozen=True)
class ValidEvent:
    """A validated, normalized, first-seen record."""

    stream: str
    record_id: str
    """event_id, or label_id for labels."""
    card_id: str
    data: dict[str, Any]
    """Exactly the keys of FIELDS_BY_STREAM[stream]. Datetimes are tz-aware UTC with
    millisecond precision, amount is a float rounded to 2 decimals, optional fields are None."""


@dataclass(frozen=True)
class Rejection:
    """A message that goes to the dead-letter queue."""

    received_at: datetime
    """Wall-clock time."""
    stream: str
    reason_code: ReasonCode
    error: str
    raw_record: str
    """The original message text (bytes decoded as UTF-8 with replacement)."""


@dataclass
class BatchStats:
    received: int = 0
    accepted: int = 0
    duplicates: int = 0
    rejected: dict[str, int] = field(default_factory=dict)

    @property
    def rejected_total(self) -> int:
        return sum(self.rejected.values())

    def add(self, other: BatchStats) -> None:
        self.received += other.received
        self.accepted += other.accepted
        self.duplicates += other.duplicates
        for key, count in other.rejected.items():
            self.rejected[key] = self.rejected.get(key, 0) + count


class EventSink(Protocol):
    def write(self, events: Sequence[ValidEvent]) -> None: ...
    def flush(self) -> None: ...
    def close(self) -> None: ...


class DeadLetterSink(Protocol):
    def write(self, rejections: Sequence[Rejection]) -> None: ...
    def flush(self) -> None: ...
    def close(self) -> None: ...


class Source(Protocol):
    def poll(self, max_messages: int, timeout_s: float) -> list[RawMessage]:
        """Up to max_messages messages; an empty list when nothing arrived within timeout_s."""
        ...

    def commit(self) -> None:
        """Mark every message returned so far as processed."""
        ...

    def close(self) -> None: ...


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def iso_ms(dt: datetime) -> str:
    """UTC ISO 8601 with milliseconds and Z, the format the simulator uses (2026-12-14T18:42:07.312Z)."""
    dt = dt.astimezone(timezone.utc)
    return dt.strftime("%Y-%m-%dT%H:%M:%S.") + f"{dt.microsecond // 1000:03d}Z"


def to_json_safe(data: Mapping[str, Any]) -> dict[str, Any]:
    """Copy of data with datetimes as iso_ms strings, for JSON messages."""
    return {k: iso_ms(v) if isinstance(v, datetime) else v for k, v in data.items()}


def content_hash(data: Mapping[str, Any]) -> str:
    """Hash of a normalized record's content: "same id, same content" is a duplicate.

    The arrival stamps (ingest_time, ingest_seq) are not content: the same event
    arriving twice has two arrivals. It can be recomputed from the stored row, so
    the tables need no extra column for the warm start.
    """
    content = {k: v for k, v in data.items() if k not in ("ingest_time", "ingest_seq")}
    text = json.dumps(to_json_safe(content), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("ascii")).hexdigest()[:32]
