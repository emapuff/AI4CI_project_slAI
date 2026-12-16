from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np

from simulator.clock import ensure_utc
from simulator.models import Card, Cardholder, TruthRecord

DEFAULT_CHANNELS: list[tuple[str, float]] = [
    ("W", 0.74),  # Web / e-commerce
    ("H", 0.06),  # Mobile / app
    ("C", 0.12),  # Card present / POS
    ("S", 0.05),  # Subscription / recurring
    ("R", 0.03),  # Retail / other
]

DEFAULT_MERCHANT_CATEGORIES: list[tuple[str, float]] = [
    ("retail", 0.32),
    ("groceries", 0.24),
    ("electronics", 0.10),
    ("travel", 0.08),
    ("dining", 0.14),
    ("digital_goods", 0.12),
]

FOREIGN_COUNTRIES: list[str] = ["US", "GB", "NL", "PL", "BG", "TR", "AE"]


def _deterministic_hex(rng: np.random.Generator, length: int = 8) -> str:
    n_bytes = (length + 1) // 2
    return rng.bytes(n_bytes).hex()[:length]


def _sample_weighted(
    rng: np.random.Generator, items: list[tuple[str, float]]
) -> str:
    labels = [x[0] for x in items]
    weights = np.asarray([x[1] for x in items], dtype=float)
    weights = weights / weights.sum()
    return str(labels[int(rng.choice(len(labels), p=weights))])


def make_transaction(
    card: Card,
    cardholder: Cardholder,
    now: datetime,
    rng: np.random.Generator,
    **overrides: Any,
) -> dict[str, Any]:
    """Build a single `transactions.raw` record shared by normal and fraud generators."""
    event_time = ensure_utc(now)
    profile = cardholder.profile

    mu = float(profile.get("amount_log_mu", 4.2))
    sigma = float(profile.get("amount_log_sigma", 0.75))
    raw_amount = float(rng.lognormal(mean=mu, sigma=sigma))
    amount = round(float(np.clip(raw_amount, 1.0, 25000.0)), 2)

    legit_rates = profile.get("legit_signal_rates") or {}
    ip_mismatch_rate = float(legit_rates.get("ip_country_mismatch", 0.046))
    ship_mismatch_rate = float(legit_rates.get("shipping_billing_mismatch", 0.085))

    if rng.random() < ip_mismatch_rate:
        ip_country = str(
            FOREIGN_COUNTRIES[int(rng.integers(0, len(FOREIGN_COUNTRIES)))]
        )
    else:
        ip_country = cardholder.usual_ip_country

    if rng.random() < ship_mismatch_rate:
        shipping_country = str(
            FOREIGN_COUNTRIES[int(rng.integers(0, len(FOREIGN_COUNTRIES)))]
        )
    else:
        shipping_country = cardholder.home_country

    has_device = bool(profile.get("has_device_metadata", False))
    device_hash = cardholder.usual_device_hash if has_device else None

    event_id = overrides.pop("event_id", None) or f"txn_{_deterministic_hex(rng, 16)}"
    is_fraud = bool(overrides.pop("is_fraud", False))
    scenario = overrides.pop("scenario", None)
    attack_id = overrides.pop("attack_id", None)
    delay_seconds = float(overrides.pop("_delay_seconds", 0.0))

    record: dict[str, Any] = {
        "stream": "transactions.raw",
        "event_id": event_id,
        "event_time": event_time,
        "user_id": cardholder.user_id,
        "card_id": card.card_id,
        "card_type": card.card_type,
        "amount": amount,
        "currency": "EUR",
        "channel": _sample_weighted(rng, DEFAULT_CHANNELS),
        "merchant_category": _sample_weighted(rng, DEFAULT_MERCHANT_CATEGORIES),
        "merchant_id": f"mch_{_deterministic_hex(rng, 6)}",
        "billing_country": cardholder.home_country,
        "shipping_country": shipping_country,
        "ip_country": ip_country,
        "device_hash": device_hash,
        "email_domain": profile.get("email_domain", "gmail.com"),
    }

    # Apply any caller overrides (used by fraud scenarios such as card_testing or cash_out)
    record.update(overrides)

    if delay_seconds > 0:
        record["_delay_seconds"] = delay_seconds

    record["_truth"] = TruthRecord(
        event_id=record["event_id"],
        card_id=card.card_id,
        is_fraud=is_fraud,
        scenario=scenario,
        attack_id=attack_id,
    ).to_dict()

    return record


def _step_arrival_probability(
    cardholder: Cardholder,
    now: datetime,
    step_seconds: float,
    rate_multiplier: float,
) -> float:
    """Compute per-step transaction probability modulated by hour-of-day and day-of-week."""
    profile = cardholder.profile
    txns_per_day = float(profile.get("txns_per_day", 2.5))

    hourly_weights = profile.get("hourly_weights")
    if hourly_weights and len(hourly_weights) == 24:
        hour_factor = float(hourly_weights[now.hour]) * 24.0
    else:
        hour_factor = 1.0

    daily_weights = profile.get("daily_weights")
    if daily_weights and len(daily_weights) == 7:
        day_factor = float(daily_weights[now.weekday()]) * 7.0
    else:
        day_factor = 1.0

    expected_per_second = (txns_per_day / 86400.0) * hour_factor * day_factor * rate_multiplier
    lam = max(expected_per_second * step_seconds, 0.0)
    return float(1.0 - np.exp(-lam))


def generate(
    rng: np.random.Generator,
    now: datetime,
    cardholders: dict[str, Cardholder],
    cards: dict[str, Card],
    config: dict[str, Any],
) -> list[dict[str, Any]]:
    """Generate legitimate transactions for a single simulation step."""
    if not cardholders or not cards:
        return []

    utc_now = ensure_utc(now)
    step_seconds = float(config.get("step_seconds", 1.0))
    rate_multiplier = float(config.get("rate_multiplier", 1.0))
    late_fraction = float(config.get("late_fraction", 0.02))
    max_delay_seconds = float(config.get("max_delay_seconds", 15.0))

    user_ids = list(cardholders.keys())
    probs = np.asarray(
        [
            _step_arrival_probability(
                cardholders[uid], utc_now, step_seconds, rate_multiplier
            )
            for uid in user_ids
        ],
        dtype=float,
    )

    draws = rng.random(len(user_ids))
    active_indices = np.nonzero(draws < probs)[0]

    records: list[dict[str, Any]] = []
    for idx in active_indices:
        ch = cardholders[user_ids[int(idx)]]
        eligible_cards = [
            cards[cid]
            for cid in ch.card_ids
            if cid in cards
            and cards[cid].status == "active"
            and cards[cid].compromised_by is None
        ]
        if not eligible_cards:
            continue

        chosen_card = eligible_cards[int(rng.integers(0, len(eligible_cards)))]
        delay = (
            float(rng.uniform(0.5, max_delay_seconds))
            if (late_fraction > 0 and rng.random() < late_fraction)
            else 0.0
        )

        txn = make_transaction(
            card=chosen_card,
            cardholder=ch,
            now=utc_now,
            rng=rng,
            is_fraud=False,
            scenario=None,
            attack_id=None,
            _delay_seconds=delay,
        )
        records.append(txn)

    return records