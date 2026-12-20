"""The agent's read-only tools: what the LLM may ask for, and a local backend.

Two halves:

- ``TOOL_SPECS``: the tools as the LLM sees them (OpenAI-compatible function
  definitions, which Ollama and vLLM servers also accept). The LLM chooses
  only *how far back* to look. The card and the cutoff are filled in by the
  agent loop from the request, so the LLM cannot look at another card or at
  records that arrived after the payment under review.
- ``ToolBackend``: the full contract Ema's MCP server (T17) implements.
  ``LocalTools`` implements the same contract from the stored simulator output,
  so the agent can be built and tested before the MCP server exists.

Cutoff rule: a record is visible only if it arrived strictly before the
payment, by ``(ingest_time, ingest_seq)``. Several records can arrive in the
same simulated second, so the time alone is not enough.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Protocol

from agent.schemas import ContextSummary, PaymentSummary, ScoreResult
from simulator.clock import parse_utc_iso

MAX_HOURS = 168  # one week; longer look-backs are clamped

TOOL_SPECS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_user_history",
            "description": (
                "Earlier payments of the card under review, oldest first, that the bank had "
                "received before this payment. Use it to compare amounts, merchants, countries "
                "and devices with the card's usual behaviour."
            ),
            "parameters": {
                "type": "object",
                "properties": {"hours": {"type": "integer", "minimum": 1, "maximum": MAX_HOURS,
                                         "description": "How many hours to look back."}},
                "required": ["hours"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_location_context",
            "description": (
                "Account events (sessions, logins, new devices) of the card's account received "
                "before this payment, with VPN/proxy, new-device and login-anomaly flags. "
                "An empty list means the context is UNKNOWN, not that the account is safe."
            ),
            "parameters": {
                "type": "object",
                "properties": {"hours": {"type": "integer", "minimum": 1, "maximum": MAX_HOURS,
                                         "description": "How many hours to look back."}},
                "required": ["hours"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "score_transaction",
            "description": "Fraud score (0-100) and risk band of an earlier payment of this card, by event_id.",
            "parameters": {
                "type": "object",
                "properties": {"event_id": {"type": "string"}},
                "required": ["event_id"],
            },
        },
    },
]
TOOL_NAMES = tuple(t["function"]["name"] for t in TOOL_SPECS)


class ToolError(Exception):
    """A tool refused or failed; the agent reports it to the LLM and goes on."""


class ToolBackend(Protocol):
    """The T17 contract. ``before_time``/``before_seq`` = the payment under review."""

    def get_user_history(self, card_id: str, before_time: str, before_seq: int,
                         hours: int = 24) -> list[PaymentSummary]: ...

    def get_location_context(self, card_id: str, before_time: str, before_seq: int,
                             hours: int = 1) -> list[ContextSummary]: ...

    def score_transaction(self, event_id: str, card_id: str, before_time: str, before_seq: int) -> ScoreResult: ...


def _key(record: dict[str, Any]) -> tuple[datetime, int]:
    seq = record.get("ingest_seq")
    return parse_utc_iso(record["ingest_time"]), -1 if seq is None else int(seq)


def _clamp_hours(hours: Any) -> int:
    try:
        h = int(hours)
    except (TypeError, ValueError) as exc:
        raise ToolError(f"hours must be an integer, got {hours!r}") from exc
    return max(1, min(h, MAX_HOURS))


class LocalTools:
    """``ToolBackend`` over stored records (simulator JSONL or the Parquet lake).

    Stand-in for the MCP server until T17 exists. Read-only: it never changes
    the records it was given.
    """

    def __init__(
        self,
        transactions: list[dict[str, Any]],
        context_events: list[dict[str, Any]],
        scorer: Any = None,
        feature_rows: list[dict[str, Any]] | None = None,
    ) -> None:
        self._txns_by_card: dict[str, list[dict[str, Any]]] = {}
        self._txn_by_id: dict[str, dict[str, Any]] = {}
        for t in sorted(transactions, key=_key):
            self._txns_by_card.setdefault(t["card_id"], []).append(t)
            self._txn_by_id.setdefault(t["event_id"], t)
        self._ctx_by_card: dict[str, list[dict[str, Any]]] = {}
        for c in sorted(context_events, key=_key):
            self._ctx_by_card.setdefault(c["card_id"], []).append(c)
        self._transactions, self._context_events = transactions, context_events
        self._scorer = scorer
        self._rows = {r["event_id"]: r for r in feature_rows} if feature_rows is not None else None
        self._scores: dict[str, float] = {}

    @classmethod
    def from_dir(cls, source: str | Path, scorer: Any = None) -> "LocalTools":
        from etl.loader import dedupe, load_table

        return cls(dedupe(load_table("transactions", source)),
                   dedupe(load_table("context_events", source)), scorer)

    # -- the contract ----------------------------------------------------
    def get_user_history(self, card_id: str, before_time: str, before_seq: int,
                         hours: int = 24) -> list[PaymentSummary]:
        return [
            PaymentSummary(
                event_id=t["event_id"], event_time=t["event_time"], amount=float(t["amount"]),
                merchant_category=t.get("merchant_category") or None, channel=t.get("channel") or None,
                ip_country=t.get("ip_country") or None, shipping_country=t.get("shipping_country") or None,
                device_hash=t.get("device_hash") or None,
            )
            for t in self._visible(self._txns_by_card, card_id, before_time, before_seq, hours)
        ]

    def get_location_context(self, card_id: str, before_time: str, before_seq: int,
                             hours: int = 1) -> list[ContextSummary]:
        return [
            ContextSummary(
                event_id=c["event_id"], event_time=c["event_time"], event_type=c.get("event_type") or "unknown",
                vpn_proxy=c.get("vpn_proxy"), new_device=c.get("new_device"), login_anomaly=c.get("login_anomaly"),
            )
            for c in self._visible(self._ctx_by_card, card_id, before_time, before_seq, hours)
        ]

    def score_transaction(self, event_id: str, card_id: str, before_time: str, before_seq: int) -> ScoreResult:
        t = self._txn_by_id.get(event_id)
        if t is None or t["card_id"] != card_id or _key(t) >= (parse_utc_iso(before_time), int(before_seq)):
            # an unknown id, another card's payment and a later payment all get the
            # same answer, so it reveals neither the future nor other cards
            raise ToolError(f"no payment {event_id!r} known at decision time")
        if self._scorer is None:
            raise ToolError("no scoring model loaded")
        if event_id not in self._scores:
            row = self._feature_rows()[event_id]
            self._scores[event_id] = float(self._scorer.score(row))
        s = self._scores[event_id]
        return ScoreResult(event_id, round(s, 4), self._scorer.risk_band(s), int(self._scorer.meta["version"]))

    # -- helpers -----------------------------------------------------------
    def _visible(self, index: dict[str, list[dict[str, Any]]], card_id: str,
                 before_time: str, before_seq: int, hours: Any) -> list[dict[str, Any]]:
        cutoff = (parse_utc_iso(before_time), int(before_seq))
        lo = cutoff[0] - timedelta(hours=_clamp_hours(hours))
        return [r for r in index.get(card_id, [])
                if _key(r) < cutoff and parse_utc_iso(r["event_time"]) > lo]

    def _feature_rows(self) -> dict[str, dict[str, Any]]:
        if self._rows is None:
            from etl.pipeline import build_features

            self._rows = {r["event_id"]: r for r in build_features(self._transactions, self._context_events)}
        return self._rows


def run_tool(backend: ToolBackend, name: str, arguments: dict[str, Any],
             card_id: str, before_time: str, before_seq: int) -> Any:
    """Run one LLM tool call with the card and cutoff of the request filled in."""
    if name == "get_user_history":
        return backend.get_user_history(card_id, before_time, before_seq, _clamp_hours(arguments.get("hours", 24)))
    if name == "get_location_context":
        return backend.get_location_context(card_id, before_time, before_seq, _clamp_hours(arguments.get("hours", 1)))
    if name == "score_transaction":
        event_id = arguments.get("event_id")
        if not isinstance(event_id, str) or not event_id:
            raise ToolError("score_transaction needs an event_id")
        return backend.score_transaction(event_id, card_id, before_time, before_seq)
    raise ToolError(f"unknown tool {name!r}; available: {', '.join(TOOL_NAMES)}")
