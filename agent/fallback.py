"""Decision used when the LLM is unavailable or answers something invalid.

Placeholder for T23 (deterministic cost-based fallback policy, week 5): the
same expected-cost rule as the T12 baseline, applied to one payment.

    allow:  expected loss = P(fraud) x amount
    alert:  expected cost = alert_eur + P(legit) x legit_miss_alert_prob x wrong_cancel_eur

ALERT_USER when allowing is expected to cost more than alerting. The score is
calibrated (score / 100 = P(fraud) at the real fraud rate), so it can be used
as a probability directly.
"""

from __future__ import annotations

from agent.prompt import DEFAULT_COSTS
from agent.schemas import AgentRequest


def cost_rule(req: AgentRequest, costs: dict[str, float] | None = None) -> tuple[str, str]:
    c = {**DEFAULT_COSTS, **(costs or {})}
    p = req.score / 100.0
    amount = float(req.payment.get("amount") or 0.0)
    allow_cost = p * amount
    alert_cost = c["alert_eur"] + (1.0 - p) * c["legit_miss_alert_prob"] * c["wrong_cancel_eur"]
    action = "ALERT_USER" if allow_cost > alert_cost else "ALLOW"
    reason = (f"cost rule: expected loss if allowed EUR {allow_cost:.2f} vs expected alert cost "
              f"EUR {alert_cost:.2f}")
    return action, reason
