"""T05: the ``user.context.events`` stream.

Emits sparse, irregular account/session context events joined to transactions
by ``card_id``. Fields, rates and timing follow
``docs/Data Sources - updated.docx`` and the interface proposal
(``docs/SIMULATOR_INTERFACE.md``, sections 3.1, 3.5, 8).

Record shape (Data Sources example)::

    {
      "stream": "user.context.events",
      "event_id": "ctx_51b0e7d4",
      "event_time": "2026-12-14T18:39:51.004Z",
      "card_id": "card_004217",
      "user_id": "user_001983",
      "event_type": "new_device",
      "vpn_proxy": true,
      "vpn_proxy_source": "synthetic",
      "new_device": true,
      "device_first_seen": "2026-12-14T18:39:51.004Z",
      "login_anomaly": false
    }

Signal rates (Umair ratios, legit vs fraud):

===============  ======  =====
signal           legit   fraud
===============  ======  =====
vpn_proxy        7.8%    16.2%
new_device       19.4%   29.3%
login_anomaly    29.9%   50.4%
===============  ======  =====

``vpn_proxy_source`` is ``"ieee"`` for the ~3.6% of flags that come from the
real IEEE-CIS field, ``"synthetic"`` otherwise.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np

from simulator.models import Card, Cardholder
from simulator.utils import iso_z, rng_hex, txn_is_fraud

STREAM = "user.context.events"

# Defaults mirror docs/SIMULATOR_INTERFACE.md section 5; the engine normally
# passes these in via the ``context_stream`` config block.
DEFAULT_CONFIG = {
    "events_per_txn": [0.05, 0.2],      # one event per 5-20 transactions
    "signal_rates": {
        "vpn_proxy": {"legit": 0.078, "fraud": 0.162},
        "new_device": {"legit": 0.194, "fraud": 0.293},
        "login_anomaly": {"legit": 0.299, "fraud": 0.504},
    },
    "vpn_proxy_ieee_share": 0.036,       # share of VPN flags from the real field
    "lateness": {
        "late_fraction": 0.05,
        "max_delay_seconds": 600,
        "very_late_fraction": 0.002,     # > 24h late, for the Week 2 processor
        "very_late_min_seconds": 86401,
        "very_late_max_seconds": 172800,
    },
}

# event_type is the dominant signal on the event, for readability/filtering.
_EVENT_TYPE_PRIORITY = ("new_device", "login_anomaly", "vpn_proxy")


def _merge_config(config: dict | None) -> dict:
    cfg = {**DEFAULT_CONFIG}
    if not config:
        return cfg
    for key, value in config.items():
        if isinstance(value, dict) and isinstance(cfg.get(key), dict):
            cfg[key] = {**cfg[key], **value}
        else:
            cfg[key] = value
    return cfg


def make_context_event(
    rng: np.random.Generator,
    now: datetime,
    card: Card,
    cardholder: Cardholder,
    is_fraud_context: bool,
    config: dict | None = None,
    forced: dict | None = None,
) -> dict:
    """Build one context event for ``card``.

    ``is_fraud_context`` selects the fraud vs legit signal rates. ``forced``
    lets a fraud scenario pin specific signals (e.g. account takeover forces
    ``new_device=True`` and ``login_anomaly=True``); unspecified signals are
    still drawn from the rates.
    """
    cfg = _merge_config(config)
    rates = cfg["signal_rates"]
    side = "fraud" if is_fraud_context else "legit"
    forced = forced or {}

    def draw(signal: str) -> bool:
        if signal in forced:
            return bool(forced[signal])
        return bool(rng.random() < rates[signal][side])

    vpn = draw("vpn_proxy")
    new_device = draw("new_device")
    login_anomaly = draw("login_anomaly")

    # Pick a descriptive event_type from whichever signals fired.
    active = {"new_device": new_device, "login_anomaly": login_anomaly, "vpn_proxy": vpn}
    event_type = next((s for s in _EVENT_TYPE_PRIORITY if active[s]), "session")

    device_first_seen = iso_z(now) if new_device else None
    vpn_source = None
    if vpn:
        vpn_source = "ieee" if rng.random() < cfg["vpn_proxy_ieee_share"] else "synthetic"

    event = {
        "stream": STREAM,
        "event_id": "ctx_" + rng_hex(rng, 8),
        "event_time": iso_z(now),
        "card_id": card.card_id,
        "user_id": card.user_id,
        "event_type": event_type,
        "vpn_proxy": vpn,
        "vpn_proxy_source": vpn_source,
        "new_device": new_device,
        "device_first_seen": device_first_seen,
        "login_anomaly": login_anomaly,
    }
    _maybe_delay(event, rng, cfg)
    return event


def account_context_events(
    rng: np.random.Generator,
    now: datetime,
    cardholder: Cardholder,
    cards_by_id: dict[str, Card],
    is_fraud_context: bool,
    config: dict | None = None,
    forced: dict | None = None,
) -> list[dict]:
    """Emit one context record per linked card (interface section 8).

    Context signals are account-level: when a user has several cards, every
    card must see the event, so the processor can join it per ``card_id``.
    """
    events: list[dict] = []
    for card_id in cardholder.card_ids:
        card = cards_by_id.get(card_id)
        if card is None:
            continue
        events.append(
            make_context_event(rng, now, card, cardholder, is_fraud_context, config, forced)
        )
    return events


def _maybe_delay(event: dict, rng: np.random.Generator, cfg: dict) -> None:
    """Attach ``_delay_seconds`` so the engine releases the event late.

    The engine holds the record back that many seconds of simulated time after
    its ``event_time`` and strips the field before emitting (interface 3.5).
    """
    late = cfg["lateness"]
    r = rng.random()
    if r < late["very_late_fraction"]:
        event["_delay_seconds"] = int(
            rng.integers(late["very_late_min_seconds"], late["very_late_max_seconds"] + 1)
        )
        event["_very_late"] = True
    elif r < late["very_late_fraction"] + late["late_fraction"]:
        event["_delay_seconds"] = int(rng.integers(1, late["max_delay_seconds"] + 1))


def generate(
    rng: np.random.Generator,
    now: datetime,
    cardholders: dict[str, Cardholder],
    cards: dict[str, Card],
    config: dict | None,
    step_transactions: list[dict],
) -> list[dict]:
    """Engine entry point (interface section 3.1).

    Called after normal traffic and fraud scenarios in the same step, with the
    transactions produced in this step. Emits roughly one context event per
    5-20 transactions, attached to the cardholders behind those transactions,
    with each signal's rate following whether that transaction is fraud.

    Fraud scenarios emit their *own* targeted context events (account takeover),
    so this generator skips transactions already marked as carrying scenario
    context to avoid double emission.
    """
    cfg = _merge_config(config)
    lo, hi = cfg["events_per_txn"]
    events: list[dict] = []

    for txn in step_transactions:
        if txn.get("_scenario_emits_context"):
            continue
        rate = float(rng.uniform(lo, hi))
        if rng.random() >= rate:
            continue
        card = cards.get(txn["card_id"])
        if card is None:
            continue
        cardholder = cardholders.get(card.user_id)
        if cardholder is None:
            continue
        is_fraud_context = txn_is_fraud(txn)
        events.extend(
            account_context_events(rng, now, cardholder, cards, is_fraud_context, cfg)
        )
    return events
