"""T23: the deterministic decision used when the LLM does not decide.

Used by the agent when the LLM is unavailable or answers something invalid, and
meant for the circuit breaker (T24), which skips the agent under load:

    action, reason = cost_rule(request, costs)

It only reads the request: no LLM, no tools, no database, no clock, no random
numbers. The same request and costs always give the same decision.

The rule compares two expected costs (``costs:`` in config/simulator.yaml):

    allow:  P(fraud) x amount
    alert:  alert_eur + P(legit) x legit_miss_alert_prob x wrong_cancel_eur

and alerts when allowing is the more expensive one; a tie is allowed. The score
is calibrated (score / 100 = P(fraud) at the real fraud rate), so it is used as
the probability directly.

The amount is unknown when it is missing or not a positive number. Unknown is
never 0: the possible loss has no limit then, so the user is asked.

A rule that also alerts on bursts of small payments was measured and not used:
see docs/FALLBACK.md and ``python -m agent.compare_fallback``.
"""

from __future__ import annotations

import math
from typing import Any

from agent.prompt import DEFAULT_COSTS
from agent.schemas import AgentRequest


def cost_rule(req: AgentRequest, costs: dict[str, float] | None = None) -> tuple[str, str]:
    """(ALLOW or ALERT_USER, reason)."""
    amount = _amount(req.payment.get("amount"))
    if amount is None:
        return "ALERT_USER", "cost rule: the amount is unknown, so the possible loss is too"
    c = {**DEFAULT_COSTS, **(costs or {})}
    p = req.score / 100.0
    allow_cost = p * amount
    alert_cost = c["alert_eur"] + (1.0 - p) * c["legit_miss_alert_prob"] * c["wrong_cancel_eur"]
    action = "ALERT_USER" if allow_cost > alert_cost else "ALLOW"
    reason = (f"cost rule: expected loss if allowed EUR {allow_cost:.2f} vs expected alert cost "
              f"EUR {alert_cost:.2f}")
    return action, reason


def _amount(value: Any) -> float | None:
    try:
        amount = float(value)
    except (TypeError, ValueError):
        return None
    return amount if math.isfinite(amount) and amount > 0 else None
