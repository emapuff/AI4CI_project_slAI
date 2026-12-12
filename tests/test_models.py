from __future__ import annotations

from datetime import datetime, timezone

from simulator.models import Card, Cardholder, TruthRecord


def test_card_and_cardholder_defaults() -> None:
    ch = Cardholder(
        user_id="user_000001",
        home_country="FR",
        home_city="Paris",
        usual_device_hash="dev_1234567890ab",
        usual_ip_country="FR",
    )
    card = Card(card_id="card_000001", user_id="user_000001", card_type="debit")

    assert ch.profile == {}
    assert ch.card_ids == []
    assert card.status == "active"
    assert card.compromised_by is None


def test_truth_record_serialization() -> None:
    truth = TruthRecord(
        event_id="txn_7f3c9a12",
        card_id="card_004217",
        is_fraud=True,
        scenario="card_testing",
        attack_id="atk_000123",
    )
    assert truth.to_dict() == {
        "event_id": "txn_7f3c9a12",
        "card_id": "card_004217",
        "is_fraud": True,
        "scenario": "card_testing",
        "attack_id": "atk_000123",
    }