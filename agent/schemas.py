"""Data shapes shared by the agent (T18), the router (T16), the MCP tools (T17)
and the action API (T19).

    router (T16) --AgentRequest--> agent (T18) --AgentDecision--> action API (T19)
                                     |   ^
                          tool call  v   |  tool result
                                  MCP tools (T17)

Rules every side follows:
- Unknown is ``None`` (or an empty list), never ``False`` or 0. The agent is
  told "UNKNOWN", which is not a sign of risk and not a sign of safety.
- Tools return only records the bank received before the payment under
  review, in arrival order ``(ingest_time, ingest_seq)`` (etl.features.arrival_key),
  so the agent never sees the future. A timestamp alone is not enough: several
  records can arrive in the same simulated second.
- Tools are read-only.
- The agent chooses ALLOW or ALERT_USER only (team doc). CANCEL is not an agent
  action: the simulator cancels when the user does not confirm an alert in time.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal, get_args

from etl.features import FEATURE_NAMES

AgentAction = Literal["ALLOW", "ALERT_USER"]
RiskBand = Literal["low", "medium", "high"]
DecisionSource = Literal["agent", "fallback"]

AGENT_ACTIONS: tuple[str, ...] = get_args(AgentAction)
RISK_BANDS: tuple[str, ...] = get_args(RiskBand)

# Payment fields the agent may see. Everything else on a record is ignored.
PAYMENT_FIELDS = (
    "event_id", "card_id", "user_id", "event_time", "ingest_time",
    "amount", "currency", "channel", "card_type", "merchant_category", "merchant_id",
    "billing_country", "shipping_country", "ip_country", "device_hash",
)


# --- Input: what the router (T16) sends to the agent -----------------------

@dataclass(frozen=True)
class AgentRequest:
    """One medium-band payment the agent has to decide."""

    event_id: str
    card_id: str
    user_id: str
    score_time: str                 # ingest_time of the payment = the moment of the decision
    ingest_seq: int                 # arrival position within score_time; tools cut off before it
    score: float                    # 0-100, P(fraud) x 100, from ml.score.Scorer
    risk_band: RiskBand
    model_version: int
    payment: dict[str, Any]         # PAYMENT_FIELDS of the raw payment; missing -> None
    features: dict[str, Any]        # exactly the FEATURE_NAMES from etl.features; unknown -> None

    def __post_init__(self) -> None:
        if self.risk_band != "medium":
            raise ValueError(f"only medium-band payments go to the agent, got {self.risk_band!r}")
        if set(self.features) != set(FEATURE_NAMES):
            raise ValueError("features must be exactly etl.features.FEATURE_NAMES (no labels, no ids)")
        if not 0.0 <= self.score <= 100.0:
            raise ValueError(f"score must be in [0, 100], got {self.score}")

    @classmethod
    def build(
        cls,
        payment: dict[str, Any],
        features: dict[str, Any],
        score: float,
        risk_band: str,
        model_version: int,
    ) -> "AgentRequest":
        """From a raw payment record and its feature row.

        Only FEATURE_NAMES are copied: a replayed ETL row also holds label,
        label_time and is_fraud, which the agent must never see.
        If the feature row carries ids, they must match the payment, so a join
        mistake cannot pair a payment with another payment's evidence.
        """
        for key in ("event_id", "card_id"):
            if features.get(key) not in (None, "") and features[key] != payment.get(key):
                raise ValueError(f"feature row {key} {features[key]!r} does not match payment {payment.get(key)!r}")
        return cls(
            event_id=payment["event_id"],
            card_id=payment["card_id"],
            user_id=payment["user_id"],
            score_time=payment.get("ingest_time") or features["score_time"],
            ingest_seq=int(payment.get("ingest_seq", features.get("ingest_seq"))),
            score=float(score),
            risk_band=risk_band,  # type: ignore[arg-type]
            model_version=model_version,
            payment={k: _unknown(payment.get(k)) for k in PAYMENT_FIELDS},
            features={k: _unknown(features.get(k)) for k in FEATURE_NAMES},
        )


# --- Tool results: what the MCP tools (T17) return --------------------------

@dataclass(frozen=True)
class ScoreResult:
    """score_transaction(event_id)"""

    event_id: str
    score: float
    risk_band: RiskBand
    model_version: int


@dataclass(frozen=True)
class PaymentSummary:
    """One item of get_user_history(card_id, before_time, before_seq, hours)."""

    event_id: str
    event_time: str
    amount: float
    merchant_category: str | None
    channel: str | None
    ip_country: str | None
    shipping_country: str | None
    device_hash: str | None


@dataclass(frozen=True)
class ContextSummary:
    """One item of get_location_context(card_id, before_time, before_seq, hours).

    An empty list means "no context known for this window" (UNKNOWN),
    not "no VPN, no new device".
    """

    event_id: str
    event_time: str
    event_type: str
    vpn_proxy: bool | None
    new_device: bool | None
    login_anomaly: bool | None


@dataclass(frozen=True)
class ToolCall:
    """One tool call the agent made, kept for the audit trail."""

    name: str
    arguments: dict[str, Any]
    ok: bool
    error: str | None = None


# --- Output: what the agent sends to the action API (T19) -------------------

@dataclass(frozen=True)
class AgentDecision:
    event_id: str
    action: AgentAction
    reason: str                                   # short, human-readable
    source: DecisionSource = "agent"              # "fallback" when the LLM failed (T23)
    unknowns: tuple[str, ...] = ()                # facts that were UNKNOWN when deciding
    tool_calls: tuple[ToolCall, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if self.action not in AGENT_ACTIONS:
            raise ValueError(f"action must be one of {AGENT_ACTIONS}, got {self.action!r}")
        if not self.reason or not self.reason.strip():
            raise ValueError("reason must not be empty")

    @property
    def tools_used(self) -> list[str]:
        return [c.name for c in self.tool_calls]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _unknown(value: Any) -> Any:
    """Empty strings count as missing, like in the ETL. False and 0 are kept."""
    return None if value is None or value == "" else value
