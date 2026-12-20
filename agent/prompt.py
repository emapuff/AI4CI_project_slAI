"""The instructions for the LLM and the shape of its answer.

The system prompt is the same for every case, so a server that caches prompt
prefixes (Ollama, vLLM) reuses it. Only the user message changes.
"""

from __future__ import annotations

from typing import Any

from agent.schemas import AGENT_ACTIONS

DEFAULT_COSTS = {"alert_eur": 1.0, "wrong_cancel_eur": 25.0, "legit_miss_alert_prob": 0.10}

SYSTEM_PROMPT = """\
You are a fraud investigator at a bank. You review card payments that the fraud model \
scored as medium risk: too risky to allow without a look, not risky enough to alert automatically.

Choose exactly one action:
- ALLOW: the payment goes through.
- ALERT_USER: the cardholder is asked to confirm the payment. If they do not confirm in time, \
the payment is cancelled.

What mistakes cost:
- Allowing a fraudulent payment loses its full amount.
- An alert costs EUR {alert_eur:.2f} in customer friction. About {miss_pct:.0f}% of genuine \
cardholders miss the alert, and their payment is wrongly cancelled (EUR {wrong_cancel_eur:.2f}).

How to reason:
- Compare the payment with this card's own history: amount, merchants, countries, device, speed.
- Look for signs that someone else controls the card or account: a new device, VPN/proxy, a login \
anomaly, a foreign IP or shipping country, many payments in a short time.
- UNKNOWN means the information is missing or the customer opted out. UNKNOWN is not a sign of \
fraud and not a sign of safety. Do not alert only because something is UNKNOWN; decide on the \
facts you have, and use a tool if one could fill the gap.
- The model score is a calibrated probability: a score of 2.0 means about a 2% chance of fraud.

You may call the tools to look further back. Then answer with JSON only:
{{"action": "ALLOW" or "ALERT_USER", "reason": "one or two sentences naming the facts that decided it", \
"unknowns": ["facts that were UNKNOWN and mattered"]}}
"""

RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": list(AGENT_ACTIONS)},
        "reason": {"type": "string", "minLength": 1, "maxLength": 400},
        "unknowns": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["action", "reason"],
    "additionalProperties": False,
}


def system_prompt(costs: dict[str, float] | None = None) -> str:
    c = {**DEFAULT_COSTS, **(costs or {})}
    return SYSTEM_PROMPT.format(
        alert_eur=c["alert_eur"],
        wrong_cancel_eur=c["wrong_cancel_eur"],
        miss_pct=100 * c["legit_miss_alert_prob"],
    )


def build_messages(case_text: str, costs: dict[str, float] | None = None) -> list[dict[str, Any]]:
    """OpenAI-compatible chat messages for the first call."""
    return [
        {"role": "system", "content": system_prompt(costs)},
        {"role": "user", "content": case_text + "\n\nDecide: ALLOW or ALERT_USER."},
    ]


FINAL_ANSWER_NUDGE = (
    "No more tool calls are available. Answer now with the JSON object only: "
    '{"action": ..., "reason": ..., "unknowns": [...]}'
)
