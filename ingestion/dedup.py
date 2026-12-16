"""In-memory deduplication of records by (stream, id), and of arrival numbers (T07).

Known limits:

- One pipeline instance serves one simulation run: ids and ``ingest_seq`` repeat between runs.
- ``max_entries`` = 5M is a few GB of memory. At 1,000 tx/s it covers about 1.4 h, so the 72 h
  retention holds only at development rates; beyond that, entries are evicted oldest-first and
  PostgreSQL's unique keys (``ON CONFLICT DO NOTHING``) are the backstop.
- The state is lost on restart; :meth:`Deduplicator.seed` warms it from PostgreSQL.
- The retention clock is the max ``seen_at`` of checked records. A ``seen_at`` more than
  ``retention`` ahead of it (a bogus far-future time) is recorded but does not move it, so one bad
  record cannot make every later entry expire at once. The first checked record sets the clock: if
  that one is far in the future, later entries are evicted right away (PostgreSQL is the backstop).
"""

from __future__ import annotations

import heapq
import logging
from collections.abc import Iterable
from datetime import datetime, timedelta, timezone
from typing import Literal, Optional

logger = logging.getLogger(__name__)

DedupResult = Literal["new", "duplicate", "conflict", "seq_taken"]
# (stream, id, content hash, seen_at, ingest_seq)
SeedEntry = tuple[str, str, str, datetime, Optional[int]]

_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
_MICROSECOND = timedelta(microseconds=1)


class Deduplicator:
    """Remembers (stream, id) -> content hash for a retention window.

    ``check`` classifies each record:

    - ``"new"``: first sighting; recorded.
    - ``"duplicate"``: same id, same content; drop and count.
    - ``"conflict"``: same id, different content; the first arrival stays.
    - ``"seq_taken"``: new id, but its ``ingest_seq`` belongs to another record; not recorded.

    Seeded entries (warm start from PostgreSQL) forward the first same-content hit once: ``check``
    returns ``"new"`` and the entry becomes a normal one. After a crash, Kafka re-delivers messages
    that PostgreSQL already has (it commits per write) but Parquet never flushed; they must reach
    Parquet again. PostgreSQL ignores them, and readers of Parquet and of the validated topics
    deduplicate by event_id (at-least-once). Seeded entries never move the retention clock.
    """

    def __init__(self, retention: timedelta = timedelta(hours=72), max_entries: int = 5_000_000) -> None:
        if retention <= timedelta(0):
            raise ValueError("retention must be positive")
        if max_entries < 1:
            raise ValueError("max_entries must be >= 1")
        self.retention = retention
        self.max_entries = max_entries
        self._retention_us = retention // _MICROSECOND
        # key -> [content_hash, seeded, ingest_seq]
        self._entries: dict[tuple[str, str], list] = {}
        # ingest_seq is one sequence over both streams (docs/WEEK2_CONTRACTS.md section 2)
        self._by_seq: dict[int, tuple[str, str]] = {}
        # (seen_at in epoch microseconds, insertion order, key); exactly one heap item per entry.
        self._heap: list[tuple[int, int, tuple[str, str]]] = []
        self._inserted = 0
        self._max_seen: int | None = None
        self._far_ahead_warned = False

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, key: object) -> bool:
        return key in self._entries

    def seq_owner(self, ingest_seq: int) -> str | None:
        """The id of the record that has this ``ingest_seq``."""
        key = self._by_seq.get(ingest_seq)
        return None if key is None else key[1]

    def check(
        self, stream: str, record_id: str, content_hash: str, seen_at: datetime, ingest_seq: int | None = None
    ) -> DedupResult:
        """Classify one record and remember it when new."""
        ts = _timestamp(seen_at)
        key = (stream, record_id)
        entry = self._entries.get(key)
        result: DedupResult
        if entry is None:
            if ingest_seq is not None and ingest_seq in self._by_seq:
                return "seq_taken"
            self._insert(key, content_hash, ts, ingest_seq, seeded=False)
            result = "new"
        elif entry[0] != content_hash:
            result = "conflict"
        elif entry[1]:
            entry[1] = False  # a seeded entry forwards its first same-content hit once
            result = "new"
        else:
            result = "duplicate"
        self._observe(ts)
        self._evict()
        return result

    def seed(self, entries: Iterable[SeedEntry]) -> int:
        """Load entries, e.g. from PostgreSQL. Returns how many were added; known ids are left unchanged."""
        added = 0
        for stream, record_id, content_hash, seen_at, ingest_seq in entries:
            key = (stream, record_id)
            if key in self._entries:
                continue
            self._insert(key, content_hash, _timestamp(seen_at), ingest_seq, seeded=True)
            added += 1
            if len(self._entries) > self.max_entries:
                self._evict()  # keep memory bounded while loading
        self._evict()
        return added

    def _insert(
        self, key: tuple[str, str], content_hash: str, ts: int, ingest_seq: int | None, *, seeded: bool
    ) -> None:
        self._entries[key] = [content_hash, seeded, ingest_seq]
        if ingest_seq is not None:
            self._by_seq.setdefault(ingest_seq, key)
        self._inserted += 1
        heapq.heappush(self._heap, (ts, self._inserted, key))

    def _observe(self, ts: int) -> None:
        """Advance the retention clock, ignoring a ``seen_at`` more than ``retention`` ahead of it."""
        if self._max_seen is None:
            self._max_seen = ts
        elif ts - self._max_seen > self._retention_us:
            if not self._far_ahead_warned:
                self._far_ahead_warned = True
                logger.warning(
                    "deduplicator: time %s is more than %s ahead of the latest %s; recorded, but the "
                    "retention clock is not moved (further occurrences are not logged)",
                    _EPOCH + ts * _MICROSECOND, self.retention, _EPOCH + self._max_seen * _MICROSECOND,
                )
        elif ts > self._max_seen:
            self._max_seen = ts

    def _evict(self) -> None:
        if self._max_seen is not None:
            cutoff = self._max_seen - self._retention_us
            while self._heap and self._heap[0][0] < cutoff:
                self._drop_oldest()
        while len(self._entries) > self.max_entries:
            self._drop_oldest()

    def _drop_oldest(self) -> None:
        key = heapq.heappop(self._heap)[2]
        seq = self._entries.pop(key)[2]
        if seq is not None and self._by_seq.get(seq) == key:
            del self._by_seq[seq]


def _timestamp(seen_at: datetime) -> int:
    """Exact epoch microseconds (integers keep the retention boundary exact)."""
    if seen_at.tzinfo is None or seen_at.utcoffset() is None:
        raise ValueError("seen_at must be timezone-aware")
    return (seen_at - _EPOCH) // _MICROSECOND
