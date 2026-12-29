"""Which payments are decided, and how: API decisions plus simulated T20 replies.

A payment has one first decision and, if that was ALERT_USER, one answer (user reply or timeout).
Everything here runs under one lock. Actions are stored before they count, so a failed insert leaves
the payment undecided. Resolved alert labels and wrong-cancellation tickets use the same connection.
"""

from __future__ import annotations

import threading
from collections.abc import Sequence
from datetime import datetime, timezone
from typing import Any, Literal, NamedTuple

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator, model_validator

from ingestion.contracts import STREAM_TRANSACTIONS, iso_ms, utc_now
from simulator.clock import parse_utc_iso

_ANSWER_SENDERS = ("user_reply", "alert_timeout")
# What each sender may send. The router's ALLOWs are not sent: they are read from the table.
_ALLOWED = {
    "router": ("ALERT_USER",),
    "agent": ("ALLOW", "ALERT_USER"),
    "fallback_policy": ("ALLOW", "ALERT_USER"),
    "user_reply": ("ALLOW", "CANCEL"),
    "alert_timeout": ("ALLOW", "CANCEL"),
}

# Never a remembered highest decision_id: ids become visible in commit order, so a row could be missed for good.
_ROUTER_ALLOWED = (
    "SELECT event_id FROM decisions WHERE decided_by = 'router' AND action = 'ALLOW' AND event_id = ANY(%s)"
)
_INSERT = (
    "INSERT INTO decisions (event_id, decided_at, action, decided_by, route, risk_score, model_version, reason,"
    " latency_ms) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)"
)
_INSERT_ALERT_LABEL = (
    "INSERT INTO labels (label_id, event_id, card_id, label, label_source, label_time)"
    " VALUES (%s, %s, %s, %s, %s, %s) ON CONFLICT (label_id) DO NOTHING"
)
_INSERT_SUPPORT_TICKET = (
    "INSERT INTO support_tickets (event_id, user_id, card_id, reason, opened_at, penalty_cost, note)"
    " SELECT %s, %s, %s, %s, %s, %s, %s"
    " WHERE NOT EXISTS (SELECT 1 FROM support_tickets WHERE event_id = %s)"
)
_STORED = (
    "SELECT t.event_id, d.action FROM transactions_raw t LEFT JOIN decisions d"
    " ON d.event_id = t.event_id AND d.decided_by = 'router' WHERE t.event_id = ANY(%s)"
)
_REJECTED = "SELECT reason_code, error FROM dead_letter_events WHERE stream = %s ORDER BY dlq_id LIMIT 1"


class DecisionBody(BaseModel):
    """The body of ``POST /actions/{action}``. The limits are those of the table."""

    model_config = ConfigDict(extra="forbid")

    event_id: str
    topic_prefix: str
    decided_by: Literal["router", "agent", "fallback_policy", "user_reply", "alert_timeout"]
    reason: str
    at: AwareDatetime | None = None
    route: Literal["low", "medium", "high"] | None = None
    risk_score: float | None = Field(None, ge=0, le=100)
    model_version: str | None = None
    latency_ms: int | None = Field(None, ge=0, le=2**31 - 1)

    @field_validator("event_id", "topic_prefix", "reason", "model_version")
    @classmethod
    def _storable(cls, value: str | None) -> str | None:
        """PostgreSQL text takes neither NUL nor a lone surrogate."""
        if value is not None and ("\x00" in value or any("\ud800" <= c <= "\udfff" for c in value)):
            raise ValueError("must not contain NUL or a lone surrogate")
        return value

    @field_validator("reason")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be empty")
        return value

    @model_validator(mode="after")
    def _at_only_for_answers(self) -> DecisionBody:
        if (self.at is None) == (self.decided_by in _ANSWER_SENDERS):
            raise ValueError("'at' is required for user_reply and alert_timeout, and refused for the others")
        return self


class UnknownPayment(LookupError):
    """This run has not emitted such a payment."""


class DecisionConflict(RuntimeError):
    """The decision contradicts what is there, or comes too late."""


class Reply(NamedTuple):
    """An answer to an alert; sorts in the order it is applied."""

    at: datetime
    ingest_seq: int
    event_id: str
    action: str
    decided_by: str


class DecisionBook:
    """One lock; the only user of its connection (autocommit)."""

    def __init__(self, connection: Any, topic_prefix: str) -> None:
        self.topic_prefix = topic_prefix
        self._connection = connection
        self._lock = threading.Lock()
        self._payments: dict[str, tuple[int, datetime]] = {}  # event_id -> (ingest_seq, ingest_time)
        self._open: set[str] = set()  # no first decision yet
        self._first: dict[str, tuple[str, str]] = {}  # event_id -> (action, decided_by)
        self._answers: dict[str, str] = {}  # event_id -> action
        self._replies: list[Reply] = []  # accepted, not yet taken by the simulator
        self._reached = datetime.min.replace(tzinfo=timezone.utc)

    # -- simulator's thread ---------------------------------------------------

    def expect(self, payments: Sequence[dict[str, Any]]) -> None:
        """Register payments before they are published, so that no decision can come too early."""
        with self._lock:
            for payment in payments:
                event_id = payment["event_id"]
                self._payments[event_id] = (payment["ingest_seq"], parse_utc_iso(payment["ingest_time"]))
                self._open.add(event_id)

    def undecided(self) -> set[str]:
        with self._lock:
            self._take_router_allows(self._open)
            return set(self._open)

    def decision(self, event_id: str) -> tuple[str, str]:
        with self._lock:
            return self._first[event_id]

    def due_replies(self, now: datetime) -> list[Reply]:
        """The answers with ``at <= now``, in order. From now on ``at <= now`` is too late."""
        with self._lock:
            self._reached = max(self._reached, now)
            due = sorted(r for r in self._replies if r.at <= now)
            self._replies = [r for r in self._replies if r.at > now]
            return due

    def where_stuck(self) -> dict[str, str]:
        with self._lock:
            waiting = sorted(self._open, key=lambda e: self._payments[e][0])
            stored = dict(self._connection.execute(_STORED, [waiting]).fetchall())
        texts = {}
        for event_id in waiting:
            if event_id not in stored:
                texts[event_id] = "ingestion has not stored it: is it running, with this POSTGRES_DB and topic prefix?"
            elif stored[event_id] == "ALERT_USER":
                texts[event_id] = "its alert was not delivered: is the worker running?"
            else:
                texts[event_id] = "medium risk and waiting for the agent, or the router is not running"
        return texts

    def rejected_payment(self) -> str | None:
        """Why ingestion rejected a payment of this run, if it did: the engine never makes an invalid one."""
        with self._lock:
            row = self._connection.execute(_REJECTED, [STREAM_TRANSACTIONS]).fetchone()
        return None if row is None else f"{row[0]}: {row[1]}"

    # -- API threads, and later T20 -------------------------------------------

    def submit(self, action: str, body: DecisionBody) -> str:
        """Store and count one decision: "accepted", or "repeated" if the same action is already there."""
        sender, event_id = body.decided_by, body.event_id
        if action not in _ALLOWED[sender]:
            raise ValueError(f"{sender} may send {' or '.join(_ALLOWED[sender])}, not {action!r}")
        with self._lock:
            if event_id not in self._payments:
                raise UnknownPayment(f"this run has not emitted a payment {event_id!r}")
            # The router's ALLOW may be stored and not yet read: it came first.
            if event_id in self._open:
                self._take_router_allows([event_id])
            answer = sender in _ANSWER_SENDERS
            existing = self._answers.get(event_id) if answer else self._first.get(event_id, (None,))[0]
            if existing == action:
                return "repeated"
            if existing is not None:
                what = "answer" if answer else "decision"
                raise DecisionConflict(f"{event_id} already has the {what} {existing}")
            if answer:
                self._check_answer(event_id, body.at)
            details = (None, None, None) if answer else (body.route, body.risk_score, body.model_version)
            if sender != "router":  # the router has stored its own row
                latency = None if answer else body.latency_ms
                self._connection.execute(
                    _INSERT,
                    [event_id, body.at if answer else utc_now(), action, sender, *details, body.reason, latency],
                )
            # Only now, after the insert, does the decision count.
            if answer:
                self._answers[event_id] = action
                self._replies.append(Reply(body.at, self._payments[event_id][0], event_id, action, sender))
            else:
                self._first[event_id] = (action, sender)
                self._open.discard(event_id)
        return "accepted"

    def time_out(self, event_id: str, at: datetime) -> None:
        """Store that the alert expired at ``at`` and its payment is cancelled.

        Not through ``submit``: the simulator is already past ``at``, and an answer for a later moment may exist.
        """
        with self._lock:
            self._connection.execute(
                _INSERT,
                [event_id, at, "CANCEL", "alert_timeout", None, None, None, "no answer to the alert in time", None],
            )
            self._answers[event_id] = "CANCEL"

    def persist_alert_outcome(
        self,
        *,
        event_id: str,
        card_id: str,
        user_id: str,
        label: str,
        label_source: str,
        label_time: datetime,
        penalty_cost: float | None = None,
    ) -> None:
        """Persist a resolved alert label and, when needed, its wrong-cancellation ticket."""
        with self._lock:
            self._connection.execute(
                _INSERT_ALERT_LABEL,
                [f"alert_{event_id}", event_id, card_id, label, label_source, label_time],
            )
            if penalty_cost is not None:
                timed_out = label_source == "alert_timeout"
                self._connection.execute(
                    _INSERT_SUPPORT_TICKET,
                    [
                        event_id,
                        user_id,
                        card_id,
                        "alert_timeout" if timed_out else "legit_payment_cancelled",
                        label_time,
                        penalty_cost,
                        "A legitimate payment was cancelled after an alert "
                        + ("timed out." if timed_out else "reply."),
                        event_id,
                    ],
                )

    # -- with the lock held ---------------------------------------------------

    def _take_router_allows(self, event_ids: Any) -> None:
        if not event_ids:
            return
        for (event_id,) in self._connection.execute(_ROUTER_ALLOWED, [list(event_ids)]).fetchall():
            self._first[event_id] = ("ALLOW", "router")
            self._open.discard(event_id)

    def _check_answer(self, event_id: str, at: datetime) -> None:
        first = self._first.get(event_id)
        if first is None or first[0] != "ALERT_USER":
            state = "is undecided" if first is None else f"has the decision {first[0]} of {first[1]}"
            raise DecisionConflict(f"no open alert: {event_id} {state}")
        arrived = self._payments[event_id][1]
        if at <= arrived:
            raise DecisionConflict(f"'at' must be after the payment's ingest_time {iso_ms(arrived)}")
        if at <= self._reached:
            raise DecisionConflict(f"too late: the simulator is already at {iso_ms(self._reached)}")
