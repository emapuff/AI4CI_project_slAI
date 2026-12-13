"""Delayed-label generator (simulator/labels.py)."""
from __future__ import annotations

from collections import defaultdict
from datetime import timedelta

from simulator.clock import parse_utc_iso
from simulator.labels import generate_delayed_labels, labels_rng


def _data(n_attacks=200, per_attack=5):
    txns, truth = [], []
    for a in range(n_attacks):
        for i in range(per_attack):
            eid = f"t{a}_{i}"
            txns.append({"event_id": eid, "event_time": f"2026-12-14T10:{i:02d}:00.000Z"})
            truth.append({"event_id": eid, "card_id": f"c{a}", "is_fraud": True,
                          "scenario": "cash_out", "attack_id": f"atk{a}"})
    txns.append({"event_id": "ok", "event_time": "2026-12-14T10:00:00.000Z"})
    truth.append({"event_id": "ok", "card_id": "c0", "is_fraud": False,
                  "scenario": None, "attack_id": None})
    return txns, truth


def test_reports_are_delayed_and_cover_whole_attacks():
    txns, truth = _data()
    labels = generate_delayed_labels(txns, truth, {}, labels_rng(42))
    assert labels and all(l["label"] == "fraud" for l in labels)
    assert "ok" not in {l["event_id"] for l in labels}
    times = {t["event_id"]: parse_utc_iso(t["event_time"]) for t in txns}
    per_attack = defaultdict(set)
    for l in labels:
        assert parse_utc_iso(l["label_time"]) - times[l["event_id"]] >= timedelta(hours=1)
        per_attack[l["event_id"].split("_")[0]].add(l["label_time"])
    assert all(len(v) == 1 for v in per_attack.values())  # one report per attack
    assert all(len([l for l in labels if l["event_id"].startswith(a + "_")]) == 5 for a in per_attack)
    share = len(per_attack) / 200
    assert 0.75 < share < 0.95  # fraud_report_prob 0.85


def test_reproducible_and_configurable():
    txns, truth = _data()
    a = generate_delayed_labels(txns, truth, {}, labels_rng(1))
    b = generate_delayed_labels(txns, truth, {}, labels_rng(1))
    assert a == b
    none = generate_delayed_labels(txns, truth, {"fraud_report_prob": 0.0}, labels_rng(1))
    assert none == []
