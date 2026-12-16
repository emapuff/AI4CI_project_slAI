"""In-memory deduplication of events by (stream, event_id) (T07).

Known limits:

- One pipeline instance serves one ``run_id``: keys do not include it, so a new simulator run
  (whose event_ids may repeat) needs a restart with a new ``--run-id``.
- ``max_entries`` = 5M is about 2-2.5 GB of memory (measured ~2.3 GB). At 1,000 tx/s it covers
  about 1.4 h, so the 72 h retention holds only at development rates; beyond that, entries are
  evicted oldest-first and PostgreSQL ``ON CONFLICT (run_id, event_id) DO NOTHING`` is the backstop.
- The state is lost on restart; :meth:`Deduplicator.seed` warms it from PostgreSQL.
- The retention clock is the max ``seen_at`` of checked events. A ``seen_at`` more than ``retention``
  ahead of it (a bogus far-future arrival time) is recorded but does not move it, so one bad record
  cannot make every later entry expire at once. The first checked event sets the clock: if that
  one is far in the future, retention eviction drops each later entry right away (dedup then falls
  back to PostgreSQL ``ON CONFLICT``) until the max is reached.
"""

from __future__ import annotations

import heapq
import logging
from collections.abc import Iterable
from datetime import datetime, timedelta, timezone
from typing import Literal

logger = logging.getLogger(__name__)

DedupResult = Literal["new", "duplicate", "conflict"]

_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
_MICROSECOND = timedelta(microseconds=1)


class Deduplicator:
    """Remembers (stream, event_id) -> payload_hash for a retention window.

    ``check`` classifies each event:

    - ``"new"``: first sighting; recorded.
    - ``"duplicate"``: same key, same payload hash; drop and count.
    - ``"conflict"``: same key, different payload hash; dead-letter as ``event_id_conflict``.

    Eviction (after every ``check`` and ``seed``): entries whose ``seen_at`` is older than
    (max ``seen_at`` so far - ``retention``), then the oldest ``seen_at`` first while there are more
    than ``max_entries``. The default 72 h covers the simulator's very late context events (<= 48 h).

    The "max ``seen_at`` so far" only moves forward through checked events, and only by at most
    ``retention`` at a time: a ``seen_at`` more than ``retention`` ahead of the current max (e.g. a
    far-future Kafka timestamp) is still recorded, but leaves the max where it is and logs one
    warning per Deduplicator. Otherwise a single year-9999 record would expire every later entry on
    insertion and switch deduplication off for the rest of the run. Seeded entries never move the
    max either (a far-future ingest_time stored in PostgreSQL would otherwise survive restarts via
    the warm-up); they are evicted against the max set by later checks.

    Seeded entries (warm start from PostgreSQL) forward the first same-hash hit once: ``check``
    returns ``"new"`` and the entry becomes a normal one. After a crash, Kafka re-delivers messages
    that PostgreSQL already has (it commits per write) but Parquet never flushed; they must reach
    Parquet again. PostgreSQL ignores them (ON CONFLICT), Parquet ``read_events`` drops repeats and
    validated-topic consumers dedup by event_id (at-least-once).
    """

    def __init__(self, retention: timedelta = timedelta(hours=72), max_entries: int = 5_000_000) -> None:
        if retention <= timedelta(0):
            raise ValueError("retention must be positive")
        if max_entries < 1:
            raise ValueError("max_entries must be >= 1")
        self.retention = retention
        self.max_entries = max_entries
        self._retention_us = retention // _MICROSECOND
        # key -> [payload_hash, seeded]
        self._entries: dict[tuple[str, str], list] = {}
        # (seen_at in epoch microseconds, insertion sequence, key); exactly one heap item per entry.
        self._heap: list[tuple[int, int, tuple[str, str]]] = []
        self._seq = 0
        self._max_seen: int | None = None
        self._far_ahead_warned = False

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, key: object) -> bool:
        return key in self._entries

    def check(self, stream: str, event_id: str, payload_hash: str, seen_at: datetime) -> DedupResult:
        """Classify one event and record it when new."""
        return self.check_with_hash(stream, event_id, payload_hash, seen_at)[0]

    def check_with_hash(
        self, stream: str, event_id: str, payload_hash: str, seen_at: datetime
    ) -> tuple[DedupResult, str | None]:
        """Like :meth:`check`, also returning the payload hash recorded first for this key (None if new)."""
        ts = _timestamp(seen_at)
        key = (stream, event_id)
        entry = self._entries.get(key)
        result: DedupResult
        first_hash: str | None = None
        if entry is None:
            self._insert(key, payload_hash, ts, seeded=False)
            result = "new"
        else:
            first_hash = entry[0]
            if entry[0] != payload_hash:
                result = "conflict"
            elif entry[1]:
                entry[1] = False  # a seeded entry forwards its first same-hash hit once
                result = "new"
            else:
                result = "duplicate"
        self._observe(ts)
        self._evict()
        return result, first_hash

    def seed(self, entries: Iterable[tuple[str, str, str, datetime]]) -> int:
        """Load (stream, event_id, payload_hash, seen_at) entries, e.g. from PostgreSQL. Returns how many were added.

        Keys already known are left unchanged. Seeded ``seen_at`` values do not move the retention
        clock (the max ``seen_at`` of checked events); they are evicted against it.
        """
        added = 0
        for stream, event_id, payload_hash, seen_at in entries:
            key = (stream, event_id)
            if key in self._entries:
                continue
            ts = _timestamp(seen_at)
            self._insert(key, payload_hash, ts, seeded=True)
            added += 1
            if len(self._entries) > self.max_entries:
                self._evict()  # keep memory bounded while loading
        self._evict()
        logger.info("deduplicator seeded with %d entries (%d retained)", added, len(self._entries))
        return added

    def _insert(self, key: tuple[str, str], payload_hash: str, ts: int, *, seeded: bool) -> None:
        self._entries[key] = [payload_hash, seeded]
        self._seq += 1
        heapq.heappush(self._heap, (ts, self._seq, key))

    def _observe(self, ts: int) -> None:
        """Advance the retention clock, ignoring a ``seen_at`` more than ``retention`` ahead of it."""
        if self._max_seen is None:
            self._max_seen = ts
        elif ts - self._max_seen > self._retention_us:
            if not self._far_ahead_warned:
                self._far_ahead_warned = True
                logger.warning(
                    "deduplicator: seen_at %s is more than %s ahead of the latest seen_at %s; recorded, but "
                    "the retention clock is not moved (further occurrences are not logged)",
                    _EPOCH + ts * _MICROSECOND, self.retention, _EPOCH + self._max_seen * _MICROSECOND,
                )
        elif ts > self._max_seen:
            self._max_seen = ts

    def _evict(self) -> None:
        heap = self._heap
        if self._max_seen is not None:
            cutoff = self._max_seen - self._retention_us
            while heap and heap[0][0] < cutoff:
                del self._entries[heapq.heappop(heap)[2]]
        while len(self._entries) > self.max_entries:
            del self._entries[heapq.heappop(heap)[2]]


def _timestamp(seen_at: datetime) -> int:
    """Exact epoch microseconds (integers keep the retention boundary exact)."""
    if seen_at.tzinfo is None or seen_at.utcoffset() is None:
        raise ValueError("seen_at must be timezone-aware")
    return (seen_at - _EPOCH) // _MICROSECOND
