"""The routing decision (T16), without any I/O.

    low    -> ALLOW, decided here
    high   -> ALERT_USER, decided here, plus a message for the user-alert queue
    medium -> no decision here: an AgentRequest for the agent queue

The bands come from the model (``ml.score.Scorer``), the features from the shared
``etl.features.FeatureBuilder``, so a payment gets the same score here as in the offline ETL.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from typing import Any

import xgboost

from agent.schemas import PAYMENT_FIELDS, AgentRequest
from etl.features import FeatureBuilder
from ml.score import Scorer

USER_ALERTS_TOPIC = "user.alerts"
AGENT_REQUESTS_TOPIC = "agent.requests"


@dataclass(frozen=True)
class Routed:
    """One payment and where it goes."""

    event_id: str
    card_id: str
    route: str
    """Risk band: low, medium or high."""
    score: float
    model_version: int
    reason: str
    action: str | None
    """ALLOW or ALERT_USER; None when the agent has to decide."""
    queue: str | None = None
    """Topic that gets ``message``; None when nobody has to be told."""
    message: dict[str, Any] | None = None


class Router:
    """Holds the per-card state, so it must see every record of a card in arrival order."""

    def __init__(self, scorer: Scorer) -> None:
        self._scorer = scorer
        self._features = FeatureBuilder()
        # Per stream, like the ETL and ingestion: ids are only unique within their stream.
        self._seen: dict[str, set[str]] = defaultdict(set)

    def process(self, records: Iterable[dict[str, Any]]) -> list[Routed]:
        """Route the payments among ``records``; one result per new payment, in the same order."""
        payments = []
        for record in records:  # one by one: a payment's features depend on the records before it
            row = self._apply(record)
            if row is not None:
                payments.append((record, row))
        if not payments:
            return []
        # One call for the whole batch: most of its time does not depend on the batch size. One thread,
        # because XGBoost needs up to 10 times longer for 2 to 20 rows when it splits them over all cores.
        with xgboost.config_context(nthread=1):
            scores = self._scorer.score_many([row for _, row in payments])
        return [self._route(payment, row, float(score)) for (payment, row), score in zip(payments, scores)]

    def warm(self, records: Iterable[dict[str, Any]]) -> None:
        """Update the card state from records that were routed before a restart."""
        for record in records:
            self._apply(record)

    def _apply(self, record: dict[str, Any]) -> dict[str, Any] | None:
        """Add one record to the card state; its feature row if it is a new payment."""
        seen = self._seen[record["stream"]]
        if record["event_id"] in seen:
            return None  # delivered twice: counting it again would change the card's features
        seen.add(record["event_id"])
        return self._features.process(record)

    def _route(self, payment: dict[str, Any], row: dict[str, Any], score: float) -> Routed:
        band = self._scorer.risk_band(score)
        bands = self._scorer.meta["risk_bands"]
        version = int(self._scorer.meta["version"])
        reason = f"{band} risk: score {score:.4f} (medium from {bands['medium']:.4f}, high from {bands['high']:.4f})"
        action = queue = message = None
        if band == "low":
            action = "ALLOW"
        elif band == "high":
            action, queue = "ALERT_USER", USER_ALERTS_TOPIC
            message = {
                "event_id": payment["event_id"],
                "card_id": payment["card_id"],
                "user_id": payment["user_id"],
                "score_time": payment["ingest_time"],
                "score": score,
                "risk_band": band,
                "model_version": version,
                "reason": reason,
                "payment": {name: payment.get(name) for name in PAYMENT_FIELDS},
            }
        else:
            queue = AGENT_REQUESTS_TOPIC
            message = asdict(AgentRequest.build(payment, row, score, band, version))
        return Routed(payment["event_id"], payment["card_id"], band, score, version, reason, action, queue, message)
