from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import yaml

from simulator.models import Card, Cardholder

DEFAULT_COUNTRIES: list[tuple[str, list[str], float]] = [
    ("FR", ["Paris", "Lyon", "Marseille", "Toulouse"], 0.30),
    ("RO", ["Bucharest", "Cluj-Napoca", "Timisoara", "Iasi"], 0.20),
    ("DE", ["Berlin", "Munich", "Hamburg", "Frankfurt"], 0.20),
    ("ES", ["Madrid", "Barcelona", "Valencia", "Seville"], 0.15),
    ("IT", ["Milan", "Rome", "Turin", "Naples"], 0.15),
]

DEFAULT_EMAIL_DOMAINS: list[tuple[str, float]] = [
    ("gmail.com", 0.50),
    ("yahoo.com", 0.15),
    ("hotmail.com", 0.12),
    ("outlook.com", 0.12),
    ("icloud.com", 0.11),
]


def load_yaml(path: str | Path) -> dict[str, Any]:
    file_path = Path(path)
    if not file_path.exists():
        return {}
    with file_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _deterministic_hex(rng: np.random.Generator, length: int = 12) -> str:
    n_bytes = (length + 1) // 2
    raw = rng.bytes(n_bytes)
    return raw.hex()[:length]


def _normalize_weights(weights: list[float]) -> np.ndarray:
    arr = np.asarray(weights, dtype=float)
    total = arr.sum()
    if total <= 0:
        return np.full(len(arr), 1.0 / len(arr))
    return arr / total


def _extract_hourly_weights(cis_cal: dict[str, Any]) -> list[float]:
    hour_dist = (
        cis_cal.get("timestamp_timedelta", {}).get("hour_of_day_distribution")
        or {}
    )
    if len(hour_dist) == 24:
        raw = [float(hour_dist.get(str(h), 0.0)) for h in range(24)]
        return _normalize_weights(raw).tolist()

    # Fallback realistic diurnal curve (quiet overnight, active daytime/evening)
    fallback = [
        0.015, 0.010, 0.008, 0.008, 0.010, 0.018,
        0.032, 0.048, 0.060, 0.065, 0.068, 0.070,
        0.072, 0.068, 0.065, 0.062, 0.064, 0.068,
        0.066, 0.058, 0.048, 0.038, 0.026, 0.018,
    ]
    return _normalize_weights(fallback).tolist()


def _extract_daily_weights(cis_cal: dict[str, Any]) -> list[float]:
    day_dist = (
        cis_cal.get("timestamp_timedelta", {}).get("day_of_week_distribution")
        or {}
    )
    if len(day_dist) == 7:
        raw = [float(day_dist.get(str(d), 0.0)) for d in range(7)]
        return _normalize_weights(raw).tolist()
    return [1.0 / 7.0] * 7


def _extract_amount_params(cis_cal: dict[str, Any]) -> tuple[float, float]:
    """Return (median_log_mu, log_sigma) derived from IEEE-CIS amount quantiles."""
    quantiles = cis_cal.get("amount", {}).get("quantiles") or {}
    q50 = float(quantiles.get("0.5", 68.0))
    q75 = float(quantiles.get("0.75", 125.0))
    q50 = max(q50, 1.0)
    q75 = max(q75, q50 * 1.1)

    mu = float(np.log(q50))
    # For a lognormal distribution, ln(Q75) - ln(Q50) = 0.6745 * sigma
    sigma = float((np.log(q75) - mu) / 0.6745)
    sigma = float(np.clip(sigma, 0.35, 1.40))
    return mu, sigma


def _extract_email_domains(
    cis_cal: dict[str, Any],
) -> tuple[list[str], np.ndarray]:
    top_domains = cis_cal.get("email_domain", {}).get("top_buyer_domains") or {}
    if top_domains:
        domains = list(top_domains.keys())
        probs = _normalize_weights([float(v) for v in top_domains.values()])
        return domains, probs

    domains = [d for d, _ in DEFAULT_EMAIL_DOMAINS]
    probs = _normalize_weights([w for _, w in DEFAULT_EMAIL_DOMAINS])
    return domains, probs


def _extract_device_coverage(cis_cal: dict[str, Any]) -> float:
    rate = cis_cal.get("device_identity_coverage", {}).get(
        "any_device_field_present_rate"
    )
    if rate is None:
        return 0.24
    return float(np.clip(rate, 0.0, 1.0))


def _extract_legit_signal_rates(ecom_cal: dict[str, Any]) -> dict[str, float]:
    signals = ecom_cal.get("signals") or {}
    defaults = {
        "ip_country_mismatch": 0.046,
        "shipping_billing_mismatch": 0.085,
        "vpn_proxy": 0.078,
        "new_device": 0.194,
        "login_anomaly": 0.299,
    }
    extracted: dict[str, float] = {}
    for key, default_val in defaults.items():
        cal_key = "vpn_proxy_gap_fill" if key == "vpn_proxy" else (
            "new_device_before_purchase" if key == "new_device" else key
        )
        val = signals.get(cal_key, {}).get("normal_rate")
        extracted[key] = float(val) if val is not None else default_val
    return extracted


def build_population(
    rng: np.random.Generator,
    n_cardholders: int,
    cardholders_cfg: dict[str, Any] | None = None,
    cis_calibration: dict[str, Any] | None = None,
    ecommerce_calibration: dict[str, Any] | None = None,
) -> tuple[dict[str, Cardholder], dict[str, Card]]:
    """Create deterministic Cardholder and Card registries from calibrated priors."""
    cfg = cardholders_cfg or {}
    cis_cal = cis_calibration or {}
    ecom_cal = ecommerce_calibration or {}

    hourly_weights = _extract_hourly_weights(cis_cal)
    daily_weights = _extract_daily_weights(cis_cal)
    base_mu, base_sigma = _extract_amount_params(cis_cal)
    domains, domain_probs = _extract_email_domains(cis_cal)
    device_metadata_rate = _extract_device_coverage(cis_cal)
    legit_rates = _extract_legit_signal_rates(ecom_cal)

    mean_txns_per_day = float(cfg.get("mean_txns_per_day", 2.5))
    multi_card_prob = float(cfg.get("multi_card_prob", 0.25))
    debit_share = float(cfg.get("debit_share", 0.65))

    countries = [c[0] for c in DEFAULT_COUNTRIES]
    country_cities = {c[0]: c[1] for c in DEFAULT_COUNTRIES}
    country_probs = _normalize_weights([c[2] for c in DEFAULT_COUNTRIES])

    cardholders: dict[str, Cardholder] = {}
    cards: dict[str, Card] = {}
    card_seq = 1

    for idx in range(1, n_cardholders + 1):
        user_id = f"user_{idx:06d}"

        country_idx = int(rng.choice(len(countries), p=country_probs))
        home_country = countries[country_idx]
        cities = country_cities[home_country]
        home_city = str(cities[int(rng.integers(0, len(cities)))])

        usual_device_hash = f"dev_{_deterministic_hex(rng, 12)}"
        email_domain = str(domains[int(rng.choice(len(domains), p=domain_probs))])

        # Personalize spending & activity rhythm mildly around calibrated priors
        user_mu = float(rng.normal(loc=base_mu, scale=0.35))
        user_sigma = float(np.clip(rng.normal(loc=base_sigma, scale=0.10), 0.25, 1.50))
        user_txns_per_day = float(
            np.clip(rng.lognormal(mean=np.log(mean_txns_per_day), sigma=0.45), 0.2, 15.0)
        )

        # Shift personal peak hour slightly (+/- 2 hours) so traffic spreads naturally
        hour_shift = int(rng.integers(-2, 3))
        personal_hourly = np.roll(hourly_weights, hour_shift).tolist()

        n_cards = 2 if rng.random() < multi_card_prob else 1
        user_card_ids: list[str] = []
        for _ in range(n_cards):
            card_id = f"card_{card_seq:06d}"
            card_seq += 1
            card_type = "debit" if rng.random() < debit_share else "credit"
            cards[card_id] = Card(
                card_id=card_id,
                user_id=user_id,
                card_type=card_type,
                status="active",
                compromised_by=None,
            )
            user_card_ids.append(card_id)

        profile: dict[str, Any] = {
            "email_domain": email_domain,
            "account_age_days": int(rng.integers(15, 2500)),
            "txns_per_day": user_txns_per_day,
            "amount_log_mu": user_mu,
            "amount_log_sigma": user_sigma,
            "hourly_weights": personal_hourly,
            "daily_weights": daily_weights,
            "has_device_metadata": bool(rng.random() < device_metadata_rate),
            "legit_signal_rates": legit_rates,
        }

        cardholders[user_id] = Cardholder(
            user_id=user_id,
            home_country=home_country,
            home_city=home_city,
            usual_device_hash=usual_device_hash,
            usual_ip_country=home_country,
            profile=profile,
            card_ids=user_card_ids,
        )

    return cardholders, cards