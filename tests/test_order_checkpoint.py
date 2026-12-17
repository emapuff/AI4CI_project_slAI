"""Verify topic-prefix checkpoints cannot be reused without explicit resume."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from ingestion.order_checkpoint import OrderCheckpointError, PostgresOrderCheckpoint


class FakeConnection:
    def __init__(self, *, exists: bool) -> None:
        self.exists = exists
        self.closed = False

    def execute(self, query: str, params: tuple = ()) -> SimpleNamespace:
        if "pg_try_advisory_lock" in query:
            return SimpleNamespace(fetchone=lambda: (True,))
        if "INSERT INTO ingestion_order_checkpoints" in query:
            if self.exists:
                return SimpleNamespace(fetchone=lambda: None)
            self.exists = True
            return SimpleNamespace(fetchone=lambda: (params[0],))
        if "SELECT 1 FROM ingestion_order_checkpoints" in query:
            row = (1,) if self.exists else None
            return SimpleNamespace(fetchone=lambda: row)
        if "SELECT last_ingest_seq" in query:
            return SimpleNamespace(fetchone=lambda: (12,))
        raise AssertionError(f"unexpected query: {query}")

    def close(self) -> None:
        self.closed = True


def test_existing_prefix_requires_explicit_resume(monkeypatch) -> None:
    connection = FakeConnection(exists=True)
    monkeypatch.setattr("ingestion.order_checkpoint.connect", lambda *args, **kwargs: connection)

    with pytest.raises(OrderCheckpointError, match="use --resume"):
        PostgresOrderCheckpoint(SimpleNamespace(), "run-a.", "group")

    assert connection.closed


def test_resume_loads_existing_durable_sequence(monkeypatch) -> None:
    connection = FakeConnection(exists=True)
    monkeypatch.setattr("ingestion.order_checkpoint.connect", lambda *args, **kwargs: connection)
    checkpoint = PostgresOrderCheckpoint(SimpleNamespace(), "run-a.", "group", resume=True)

    assert checkpoint.load() == 12
    checkpoint.close()
    assert connection.closed
