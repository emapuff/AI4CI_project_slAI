"""Tests for the user.context.events stream (T05)."""

from __future__ import annotations

from datetime import timedelta

import numpy as np

from simulator.context_stream import (
    DEFAULT_CONFIG,
    account_context_events,
    generate,
    make_context_event,
)
from simulator.utils import iso_z

from conftest import rng, small_population, utc


def test_event_schema_matches_doc():
    cardholders, cards = small_population()
    card = next(iter(cards.values()))
    ch = cardholders[card.user_id]
    ev = make_context_event(rng(3), utc(), card, ch, is_fraud_context=False)
    expected = {
        "stream", "event_id", "event_time", "card_id", "user_id", "event_type",
        "vpn_proxy", "vpn_proxy_source", "new_device", "device_first_seen", "login_anomaly",
    }
    public = {k for k in ev if not k.startswith("_")}
    assert public == expected, public
    assert ev["stream"] == "user.context.events"
    assert ev["event_id"].startswith("ctx_")
    assert ev["event_time"].endswith("Z") and "." in ev["event_time"]
    assert ev["card_id"] == card.card_id and ev["user_id"] == card.user_id


def test_iso_has_milliseconds():
    assert iso_z(utc(h=18, mi=42, s=7)) == "2026-12-14T18:42:07.000Z"


def test_device_first_seen_only_with_new_device():
    r = rng(7)
    cardholders, cards = small_population()
    card = next(iter(cards.values()))
    ch = cardholders[card.user_id]
    for _ in range(200):
        ev = make_context_event(r, utc(), card, ch, is_fraud_context=True)
        if ev["new_device"]:
            assert ev["device_first_seen"] is not None
        else:
            assert ev["device_first_seen"] is None


def test_vpn_source_only_when_vpn():
    r = rng(11)
    cardholders, cards = small_population()
    card = next(iter(cards.values()))
    ch = cardholders[card.user_id]
    for _ in range(200):
        ev = make_context_event(r, utc(), card, ch, is_fraud_context=True)
        if ev["vpn_proxy"]:
            assert ev["vpn_proxy_source"] in ("ieee", "synthetic")
        else:
            assert ev["vpn_proxy_source"] is None


def test_signal_rates_within_tolerance():
    """Over many draws, each signal lands near its configured rate."""
    r = rng(123)
    cardholders, cards = small_population()
    card = next(iter(cards.values()))
    ch = cardholders[card.user_id]
    n = 20000
    for side, is_fraud in (("legit", False), ("fraud", True)):
        counts = {"vpn_proxy": 0, "new_device": 0, "login_anomaly": 0}
        for _ in range(n):
            ev = make_context_event(r, utc(), card, ch, is_fraud_context=is_fraud)
            for s in counts:
                counts[s] += int(ev[s])
        for s, c in counts.items():
            target = DEFAULT_CONFIG["signal_rates"][s][side]
            observed = c / n
            assert abs(observed - target) < 0.02, (side, s, observed, target)


def test_account_level_one_event_per_card():
    cardholders, cards = small_population()
    # pick a cardholder with 2 cards
    ch = next(c for c in cardholders.values() if len(c.card_ids) == 2)
    evs = account_context_events(rng(5), utc(), ch, cards, is_fraud_context=False)
    assert len(evs) == 2
    assert {e["card_id"] for e in evs} == set(ch.card_ids)
    assert all(e["user_id"] == ch.user_id for e in evs)


def test_reproducible_from_seed():
    cardholders, cards = small_population()
    card = next(iter(cards.values()))
    ch = cardholders[card.user_id]
    a = make_context_event(rng(99), utc(), card, ch, is_fraud_context=False)
    b = make_context_event(rng(99), utc(), card, ch, is_fraud_context=False)
    assert a == b


def test_generate_skips_scenario_context_transactions():
    cardholders, cards = small_population()
    cid = next(iter(cards))
    txns = [
        {"card_id": cid, "_is_fraud": True, "_scenario_emits_context": True},
    ]
    out = generate(rng(1), utc(), cardholders, cards, None, txns)
    assert out == []


def test_lateness_produces_some_delayed_events():
    """Delays are attached to a small fraction of events."""
    r = rng(2024)
    cardholders, cards = small_population()
    card = next(iter(cards.values()))
    ch = cardholders[card.user_id]
    delayed = very_late = 0
    n = 30000
    for _ in range(n):
        ev = make_context_event(r, utc(), card, ch, is_fraud_context=False)
        if "_delay_seconds" in ev:
            delayed += 1
            if ev.get("_very_late"):
                very_late += 1
    # Config: ~5% late, ~0.2% very late. Allow wide tolerance.
    assert 0.03 < delayed / n < 0.08, delayed / n
    assert very_late > 0
