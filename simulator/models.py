from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal

StreamName = Literal["transactions.raw", "user.context.events"]
DecisionAction = Literal["ALLOW", "ALERT_USER", "CANCEL"]
CardStatus = Literal["active", "blocked"]
ScenarioName = Literal["card_testing", "cash_out", "account_takeover"]
AlertOutcome = Literal["confirmed", "cancelled", "uncertain"]


@dataclass
class Cardholder:
    user_id: str
    home_country: str
    home_city: str
    usual_device_hash: str
    usual_ip_country: str
    profile: dict[str, Any] = field(default_factory=dict)
    card_ids: list[str] = field(default_factory=list)
    # Mutable session/account state. Account takeover (T03) changes these
    # while an attack runs and restores the previous values when it ends.
    # None means "use the usual value" (usual_device_hash / usual_ip_country).
    current_device_hash: str | None = None
    current_ip_country: str | None = None
    shipping_address: str | None = None


@dataclass
class Card:
    card_id: str
    user_id: str
    card_type: str
    status: CardStatus = "active"
    compromised_by: str | None = None


@dataclass
class TruthRecord:
    event_id: str
    card_id: str
    is_fraud: bool
    scenario: ScenarioName | None = None
    attack_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "card_id": self.card_id,
            "is_fraud": self.is_fraud,
            "scenario": self.scenario,
            "attack_id": self.attack_id,
        }


@dataclass
class DelayedRecord:
    emit_at: datetime
    record: dict[str, Any]


@dataclass
class PendingAlert:
    event_id: str
    card_id: str
    user_id: str
    is_fraud: bool
    scenario: ScenarioName | None
    attack_id: str | None
    created_at: datetime
    expires_at: datetime
    outcome: AlertOutcome | None = None
    resolved_at: datetime | None = None
    response_action: Literal["ALLOW", "CANCEL"] | None = None
    resolved_by: str | None = None