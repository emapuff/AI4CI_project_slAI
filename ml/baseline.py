"""T12: ML-Threshold-Only baseline. Score >= threshold -> ALERT_USER, else ALLOW.

No agent. What each decision costs (``costs:`` in config/simulator.yaml):

    fraud, ALLOW       the amount is lost
    fraud, ALERT_USER  the attacker cannot confirm, the alert times out and
                       the payment is cancelled: cost alert_eur
    legit, ALLOW       0
    legit, ALERT_USER  alert_eur, plus wrong_cancel_eur when the real user
                       misses the alert (probability legit_miss_alert_prob)

The threshold is the one with the lowest expected cost on the calibration
split, at the real fraud rate (``model.target_fraud_rate``).

``decide`` returns the immediate action. ``CANCEL`` is not chosen by the
baseline: it follows later, when an ALERT_USER times out or the user answers
"not me" (``SimulationEngine.apply_decision``). A timeout stays labelled
"uncertain", even though the payment is cancelled.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ml.metrics import prevalence_weights

DEFAULT_COSTS = {"alert_eur": 1.0, "wrong_cancel_eur": 25.0, "legit_miss_alert_prob": 0.10}


def decide(score: float, threshold: float) -> str:
    return "ALERT_USER" if score >= threshold else "ALLOW"


def expected_cost(y, score, amount, threshold, costs=None, target_rate=None) -> float:
    """Expected cost per 1,000 transactions at the target fraud rate."""
    c = {**DEFAULT_COSTS, **(costs or {})}
    y, score, amount = np.asarray(y), np.asarray(score, dtype=float), np.asarray(amount, dtype=float)
    alert = score >= threshold
    per_row = np.where(
        y == 1,
        np.where(alert, c["alert_eur"], amount),
        np.where(alert, c["alert_eur"] + c["legit_miss_alert_prob"] * c["wrong_cancel_eur"], 0.0),
    )
    w = prevalence_weights(y, target_rate)
    return float(1000 * np.sum(w * per_row) / np.sum(w))


def choose_threshold(y, score, amount, costs=None, target_rate=None) -> tuple[float, float]:
    """Threshold with the lowest expected cost. Returns (threshold, cost).

    Candidates: every distinct score (alert it and above), plus 0 (alert all)
    and 101 (alert nothing).
    """
    candidates = [101.0, 0.0] + sorted({float(s) for s in np.asarray(score, dtype=float)})
    best = (101.0, float("inf"))
    for t in candidates:
        cost = expected_cost(y, score, amount, t, costs, target_rate)
        if cost < best[1]:
            best = (t, cost)
    return best


def summary(y, score, amount, threshold, costs=None, target_rate=None) -> dict[str, Any]:
    y, score = np.asarray(y), np.asarray(score, dtype=float)
    alert = score >= threshold
    w = prevalence_weights(y, target_rate)
    legit = y == 0
    return {
        "threshold": threshold,
        "cost_per_1000_txn_eur": round(expected_cost(y, score, amount, threshold, costs, target_rate), 2),
        "cost_per_1000_txn_allow_all_eur": round(expected_cost(y, score, amount, 101.0, costs, target_rate), 2),
        "fraud_caught": float(np.mean(alert[y == 1])) if (y == 1).any() else None,
        "fraud_eur_caught_share": float(np.sum(np.asarray(amount)[(y == 1) & alert]) / max(np.sum(np.asarray(amount)[y == 1]), 1e-9)),
        "alerts_per_1000_legit": round(1000 * float(np.sum(w[legit & alert]) / max(np.sum(w[legit]), 1e-9)), 2),
    }
