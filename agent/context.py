"""Turn a payment, its features and the tool results into short text for the LLM.

The T18 rule lives here: missing or opted-out context is written as UNKNOWN,
never as "no" or 0. UNKNOWN is not evidence of fraud and not evidence of
safety. Examples:

- no account event in the window      -> "account context: UNKNOWN", not "no VPN"
- no device_hash on the payment       -> "device: UNKNOWN", not "new device"
- first payment of the card           -> "card history: UNKNOWN", not "normal"
- card-not-present payment (web, app) -> "physical location: UNKNOWN"

GPS was dropped from the project (docs/WEEK2_CONTRACTS.md): the only location
signals are the IP, billing and shipping countries.

Values may come typed (live, from FeatureBuilder) or as CSV strings (replay of
a stored table), so every reader below accepts both.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

from agent.schemas import AgentRequest, ContextSummary, PaymentSummary

UNKNOWN = "UNKNOWN"

# engine channel codes (simulator/transactions.py)
CHANNELS = {
    "W": ("web / e-commerce", False),
    "H": ("mobile app", False),
    "S": ("subscription / recurring", False),
    "C": ("card present / POS", True),
    "R": ("retail / other", True),
}


@dataclass(frozen=True)
class CaseText:
    text: str
    unknowns: tuple[str, ...]   # short names, also stored on AgentDecision


# -- readers for typed or CSV-string values ---------------------------------

def _missing(v: Any) -> bool:
    return v is None or v == "" or v == "None"


def as_bool(v: Any) -> bool | None:
    if _missing(v):
        return None
    if isinstance(v, str):
        return v.strip().lower() in ("true", "1")
    return bool(v)


def as_float(v: Any) -> float | None:
    return None if _missing(v) else float(v)


def as_int(v: Any) -> int | None:
    return None if _missing(v) else int(float(v))


def _yes_no(v: bool | None) -> str:
    return UNKNOWN if v is None else ("yes" if v else "no")


def _eur(v: float | None) -> str:
    return UNKNOWN if v is None else f"EUR {v:,.2f}"


def _age(seconds: float | None) -> str:
    if seconds is None:
        return UNKNOWN
    if seconds < 120:
        return f"{seconds:.0f} s ago"
    if seconds < 7200:
        return f"{seconds / 60:.0f} min ago"
    return f"{seconds / 3600:.1f} h ago"


def _hhmmss(iso: str) -> str:
    return iso[11:19] if len(iso) >= 19 else iso


# -- the case ----------------------------------------------------------------

def describe_case(
    req: AgentRequest,
    history: Iterable[PaymentSummary] | None = None,
    context: Iterable[ContextSummary] | None = None,
    bands: dict[str, float] | None = None,
    history_hours: int = 24,
    context_hours: int = 24,
    history_total: int | None = None,
    context_total: int | None = None,
) -> CaseText:
    """The user message of the first LLM call. ``None`` lists = lookup failed."""
    p, f = req.payment, req.features
    unknowns: list[str] = []

    def unknown(name: str) -> str:
        if name not in unknowns:
            unknowns.append(name)
        return UNKNOWN

    channel = p.get("channel")
    ch_name, present = CHANNELS.get(channel or "", (None, None))
    lines = [f"Payment {req.event_id} at {req.score_time[:19].replace('T', ' ')} UTC"]
    lines.append(
        f"  Amount: {_eur(as_float(p.get('amount')))} | merchant: {p.get('merchant_category') or unknown('merchant category')}"
        f" | channel: {ch_name or unknown('channel')}"
        + ("" if present is None else (" (card present)" if present else " (card not present)"))
    )
    lines.append(
        f"  Card: {p.get('card_type') or UNKNOWN}, billed in {p.get('billing_country') or unknown('billing country')}"
        f" | IP country: {p.get('ip_country') or unknown('IP country')}"
        f" | shipping country: {p.get('shipping_country') or unknown('shipping country')}"
    )
    if present is False:
        lines.append(f"  Physical location of the buyer: {unknown('physical location')} (card-not-present payment)")
    lines.append(f"  Device: {p.get('device_hash') or unknown('device')}"
                 + (" (not sent with this payment)" if not p.get("device_hash") else ""))

    band_txt = ""
    if bands:
        band_txt = f" {bands['medium']:.2f} to {bands['high']:.2f}; automatic alerts start at {bands['high']:.2f}"
    lines.append(f"Model: fraud score {req.score:.2f} / 100 ({req.risk_band} band{band_txt}; model v{req.model_version})")

    # card behaviour (features)
    mean = as_float(f.get("card_amount_mean"))
    lines.append("Card activity before this payment:")
    if mean is None:
        lines.append(f"  card history: {unknown('card history')} (no earlier payment of this card known)")
    else:
        ratio = as_float(f.get("amount_to_card_mean"))
        lines.append(
            f"  payments in last 10 min / 1 h / 24 h: {as_int(f.get('txn_count_10m'))} / {as_int(f.get('txn_count_1h'))}"
            f" / {as_int(f.get('txn_count_24h'))} (sum 1 h {_eur(as_float(f.get('amount_sum_1h')))},"
            f" 24 h {_eur(as_float(f.get('amount_sum_24h')))})"
        )
        lines.append(
            f"  previous payment: {_age(as_float(f.get('seconds_since_last_txn')))}"
            f" | distinct merchants 1 h: {as_int(f.get('distinct_merchants_1h'))}"
        )
        lines.append(
            f"  card average amount {_eur(mean)}; this payment is "
            + (f"{ratio:.2f}x the average" if ratio is not None else UNKNOWN)
        )
        dev_new = as_bool(f.get("device_new_for_card"))
        lines.append("  device new for this card: "
                     + (_yes_no(dev_new) if dev_new is not None else unknown("device new for card")))
    mism_ip = as_bool(f.get("ip_country_mismatch"))
    mism_ship = as_bool(f.get("shipping_country_mismatch"))
    lines.append(f"  IP country differs from billing country: {_yes_no(mism_ip)}"
                 f" | shipping country differs: {_yes_no(mism_ship)}")

    # account context (features, last 1 h)
    lines.append("Account context (sessions, logins, VPN, devices):")
    if as_bool(f.get("ctx_observed_1h")):
        lines.append(
            f"  last 1 h: VPN/proxy {_yes_no(as_bool(f.get('ctx_vpn_proxy_1h')))}, new device"
            f" {_yes_no(as_bool(f.get('ctx_new_device_1h')))}, login anomaly {_yes_no(as_bool(f.get('ctx_login_anomaly_1h')))}"
        )
    else:
        lines.append(f"  last 1 h: {unknown('account context (last 1 h)')} (no account event received;"
                     " not evidence either way)")
    lines.append(
        f"  events last 24 h: {as_int(f.get('ctx_events_24h'))} | last event: {_age(as_float(f.get('seconds_since_last_context')))}"
        f" | last new device: {_age(as_float(f.get('seconds_since_new_device')))}"
    )

    # prefetched tool results
    history = None if history is None else list(history)
    context = None if context is None else list(context)
    lines.append(f"Earlier payments of this card (last {history_hours} h"
                 + (f", newest {len(history)} of {history_total}" if history is not None and history_total
                    and history_total > len(history) else "") + "):")
    lines.append(describe_history(history, unknown))
    lines.append(f"Account events (last {context_hours} h"
                 + (f", newest {len(context)} of {context_total}" if context is not None and context_total
                    and context_total > len(context) else "") + "):")
    lines.append(describe_context(context, unknown, context_hours))

    lines.append("Unknown facts: " + (", ".join(unknowns) if unknowns else "none"))
    return CaseText("\n".join(lines), tuple(unknowns))


def describe_history(items: Iterable[PaymentSummary] | None, unknown=None) -> str:
    if items is None:
        return "  " + (unknown("card history lookup") if unknown else UNKNOWN) + " (lookup failed)"
    items = list(items)
    if not items:
        return "  none received in this window"
    return "\n".join(
        f"  {t.event_id}  {_hhmmss(t.event_time)}  {_eur(t.amount)}  {t.merchant_category or UNKNOWN}"
        f"  {CHANNELS.get(t.channel or '', (t.channel or UNKNOWN,))[0]}"
        f"  IP {t.ip_country or UNKNOWN}  ship {t.shipping_country or UNKNOWN}  device {t.device_hash or UNKNOWN}"
        for t in items
    )


def describe_context(items: Iterable[ContextSummary] | None, unknown=None, hours: int | None = None) -> str:
    label = f"account context (last {hours} h)" if hours else "account context"
    if items is None:
        return "  " + (unknown(label + " lookup") if unknown else UNKNOWN) + " (lookup failed)"
    items = list(items)
    if not items:
        return "  " + (unknown(label) if unknown else UNKNOWN) + " (no events; not evidence either way)"
    return "\n".join(
        f"  {_hhmmss(c.event_time)}  {c.event_type}  VPN/proxy {_yes_no(c.vpn_proxy)}"
        f"  new device {_yes_no(c.new_device)}  login anomaly {_yes_no(c.login_anomaly)}"
        for c in items
    )


def describe_score(s: Any) -> str:
    return f"  {s.event_id}: score {s.score:.2f} / 100, {s.risk_band} band (model v{s.model_version})"
