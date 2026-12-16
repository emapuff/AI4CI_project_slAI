"""In-memory sinks, for tests and for runs without PostgreSQL."""

from __future__ import annotations

from collections.abc import Sequence

from ingestion.contracts import Rejection, ValidEvent


class MemoryEventSink:
    """Keeps every written event in ``events``."""

    def __init__(self) -> None:
        self.events: list[ValidEvent] = []
        self.write_count = 0
        self.flush_count = 0
        self.closed = False

    def write(self, events: Sequence[ValidEvent]) -> None:
        self.events.extend(events)
        self.write_count += 1

    def flush(self) -> None:
        self.flush_count += 1

    def close(self) -> None:
        self.closed = True


class MemoryDeadLetterSink:
    """Keeps every written rejection in ``rejections``."""

    def __init__(self) -> None:
        self.rejections: list[Rejection] = []
        self.write_count = 0
        self.flush_count = 0
        self.closed = False

    def write(self, rejections: Sequence[Rejection]) -> None:
        self.rejections.extend(rejections)
        self.write_count += 1

    def flush(self) -> None:
        self.flush_count += 1

    def close(self) -> None:
        self.closed = True
