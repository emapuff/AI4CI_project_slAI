"""The agent's tools (``agent.tools.ToolBackend``) over PostgreSQL.

A call loads the card's records that arrived before the payment under review and
answers with ``LocalTools`` over them, so the window, the refusals, the features
and the score are the same code, and the same result, as offline.
"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Any

import psycopg
from psycopg.rows import dict_row

from agent.schemas import ContextSummary, PaymentSummary, ScoreResult
from agent.tools import LocalTools
from infra.postgres import connect
from infra.settings import Settings
from ingestion.contracts import iso_ms
from ml.score import Scorer
from simulator.clock import parse_utc_iso

# The cutoff of agent.tools, on the (card_id, ingest_seq) index. No ORDER BY: LocalTools sorts by arrival.
_BEFORE = "SELECT * FROM {} WHERE card_id = %s AND (ingest_time, ingest_seq) < (%s, %s)"
_TRANSACTIONS = _BEFORE.format("transactions_raw")
_CONTEXT = _BEFORE.format("user_context_events")


class PostgresTools:
    """Read-only, and one connection per call: safe in any thread and after a PostgreSQL restart."""

    def __init__(self, settings: Settings, scorer: Scorer) -> None:
        self._settings, self._scorer = settings, scorer

    def get_user_history(self, card_id: str, before_time: str, before_seq: int,
                         hours: int = 24) -> list[PaymentSummary]:
        tools = self._before(card_id, before_time, before_seq)
        return tools.get_user_history(card_id, before_time, before_seq, hours)

    def get_location_context(self, card_id: str, before_time: str, before_seq: int,
                             hours: int = 1) -> list[ContextSummary]:
        tools = self._before(card_id, before_time, before_seq)
        return tools.get_location_context(card_id, before_time, before_seq, hours)

    def score_transaction(self, event_id: str, card_id: str, before_time: str, before_seq: int) -> ScoreResult:
        # event_id comes from the LLM and never reaches SQL: it is looked up among this card's payments.
        tools = self._before(card_id, before_time, before_seq)
        return tools.score_transaction(event_id, card_id, before_time, before_seq)

    def _connect(self) -> psycopg.Connection:
        return connect(self._settings, autocommit=True, row_factory=dict_row,
                       options="-c default_transaction_read_only=on")

    def _before(self, card_id: str, before_time: str, before_seq: int) -> LocalTools:
        """``LocalTools`` over what had arrived about the card before the payment under review."""
        cutoff = (card_id, parse_utc_iso(before_time), int(before_seq))
        with self._connect() as conn:
            # On the wrong database every list would be empty, and the agent would decide on "UNKNOWN".
            if conn.execute("SELECT 1 FROM transactions_raw"
                            " WHERE card_id = %s AND ingest_time = %s AND ingest_seq = %s", cutoff).fetchone() is None:
                raise RuntimeError(
                    f"the payment under review ({card_id}, {before_time}, seq {before_seq}) is not stored in the"
                    f" database {self._settings.postgres_db!r}: is POSTGRES_DB the database of this run?"
                )
            transactions, events = ([_record(row) for row in conn.execute(query, cutoff)]
                                    for query in (_TRANSACTIONS, _CONTEXT))
        return LocalTools(transactions, events, self._scorer)


def _record(row: dict[str, Any]) -> dict[str, Any]:
    """A stored row as the simulator wrote it: times as ISO strings, the amount as float."""
    return {
        name: iso_ms(value) if isinstance(value, datetime) else float(value) if isinstance(value, Decimal) else value
        for name, value in row.items()
    }
