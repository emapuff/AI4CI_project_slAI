"""Types shared by every part of the ingestion service.

Flow::

    Source.poll() -> RawMessage -> IngestionPipeline.process()
        valid      -> ValidEvent -> EventSink.write()       (PostgreSQL, Parquet, validated topics)
        duplicate  -> dropped, counted
        invalid    -> Rejection  -> DeadLetterSink.write()  (PostgreSQL dead_letter_events)

    IngestionPipeline.checkpoint() flushes every sink; only then does the caller
    call Source.commit(). A crash before that re-delivers the messages
    (at-least-once), and deduplication plus ON CONFLICT DO NOTHING absorb them.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal, Protocol

STREAM_TRANSACTIONS = "transactions.raw"
STREAM_CONTEXT = "user.context.events"
STREAMS: tuple[str, ...] = (STREAM_TRANSACTIONS, STREAM_CONTEXT)

# Validated, normalized events for the online stream processor (T09), keyed by card_id.
VALIDATED_TOPICS: dict[str, str] = {
    STREAM_TRANSACTIONS: "transactions.validated",
    STREAM_CONTEXT: "user.context.events.validated",
}

# Keys of ValidEvent.data, in storage column order.
TRANSACTION_FIELDS: tuple[str, ...] = (
    "event_id",
    "event_time",
    "ingest_time",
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
)
CONTEXT_FIELDS: tuple[str, ...] = (
    "event_id",
    "event_time",
    "ingest_time",
    "user_id",
    "card_id",
    "event_type",
    "vpn_proxy",
    "vpn_proxy_source",
    "new_device",
    "device_first_seen",
    "login_anomaly",
)
FIELDS_BY_STREAM: dict[str, tuple[str, ...]] = {
    STREAM_TRANSACTIONS: TRANSACTION_FIELDS,
    STREAM_CONTEXT: CONTEXT_FIELDS,
}

ErrorType = Literal["invalid_json", "unknown_stream", "schema_validation", "event_id_conflict"]
ERROR_TYPES: tuple[str, ...] = ("invalid_json", "unknown_stream", "schema_validation", "event_id_conflict")


@dataclass(frozen=True)
class RawMessage:
    """One message as it arrived, before any validation."""

    stream: str
    """Stream/topic it arrived on: one of STREAMS, or anything else (then rejected as unknown_stream)."""
    payload: bytes | str | Mapping[str, Any]
    """JSON text (bytes or str) or an already-parsed mapping."""
    source: str
    """Where it came from, for the dead-letter queue: "kafka:<topic>/<partition>@<offset>", "file:<path>:<line>"."""
    arrival_time: datetime | None = None
    """When the system received it (UTC). None -> the pipeline uses the record's
    optional "emitted_at" envelope field, else its clock."""


@dataclass(frozen=True)
class ValidEvent:
    """A validated, normalized, first-seen event."""

    stream: str
    run_id: str
    event_id: str
    card_id: str
    data: dict[str, Any]
    """Exactly the keys of FIELDS_BY_STREAM[stream]. Datetimes are tz-aware UTC with
    millisecond precision, amount is a float rounded to 2 decimals, optional fields are None."""
    payload_hash: str
    """Hash of the normalized content without ingest_time (32 hex chars)."""


@dataclass(frozen=True)
class Rejection:
    """A message that goes to the dead-letter queue."""

    run_id: str
    stream: str
    error_type: ErrorType
    errors: list[dict[str, Any]]
    """JSON-serializable details, e.g. [{"loc": ["amount"], "msg": "...", "type": "..."}]."""
    raw_payload: str
    """The original message text (bytes decoded as UTF-8 with replacement)."""
    source: str
    received_at: datetime
    event_id: str | None = None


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
