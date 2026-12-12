"""Shared test fixtures."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np

from simulator.models import Card, Cardholder


def utc(y=2026, mo=12, d=14, h=12, mi=0, s=0):
    return datetime(y, mo, d, h, mi, s, tzinfo=timezone.utc)


def rng(seed=0):
    return np.random.default_rng(seed)


def small_population(n=20, seed=1):
    r = np.random.default_rng(seed)
    cardholders: dict[str, Cardholder] = {}
    cards: dict[str, Card] = {}
    for i in range(n):
        uid = f"user_{i:06d}"
        n_cards = 1 + int(i % 4 == 0)  # every 4th user has 2 cards
        card_ids = []
        for j in range(n_cards):
            cid = f"card_{i:06d}{j}"
            cards[cid] = Card(card_id=cid, user_id=uid, card_type="debit")
            card_ids.append(cid)
        cardholders[uid] = Cardholder(
            user_id=uid, home_country="FR", home_city="Lyon",
            usual_device_hash=f"dev{i:05d}", usual_ip_country="FR", card_ids=card_ids,
        )
    return cardholders, cards
