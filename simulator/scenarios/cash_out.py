"""Cash-out: a short sequence of high-value transactions that drains a card.

Once an attacker controls a card they extract value fast, before the card is
blocked: a few large purchases in quick succession. Amounts are well above the
cardholder's normal range (IEEE-CIS mean ~135 EUR, 95th percentile ~445 EUR),
and the burst is short.
"""

from __future__ import annotations

from simulator.transactions import make_transaction

from .base import Attack, Scenario, foreign_country


class CashOutScenario(Scenario):
    name = "cash_out"

    @staticmethod
    def default_config() -> dict:
        return {
            "burst_size": [2, 6],              # number of high-value hits
            "amount_range": [400.0, 2500.0],   # well above normal spend
            "txns_per_step": [1, 2],
            "channels": ["C", "W", "H"],       # POS, web, mobile (engine codes)
            "merchant_categories": ["electronics", "travel", "retail"],
            "ip_mismatch_prob": 0.5,           # online hits from a foreign IP
        }

    def start(self, rng, now, card, cardholder, cards) -> Attack:
        lo, hi = self.config["burst_size"]
        total = int(rng.integers(lo, hi + 1))
        attack = Attack(
            attack_id=self.new_attack_id(rng),
            scenario=self.name,
            card_id=card.card_id,
            user_id=card.user_id,
            started_at=now,
            state={"remaining": total},
        )
        card.compromised_by = attack.attack_id
        return attack

    def step(self, rng, now, attack, card, cardholder, cards) -> list[dict]:
        cfg = self.config
        st = attack.state
        records: list[dict] = []
        lo, hi = cfg["txns_per_step"]
        n = min(int(rng.integers(lo, hi + 1)), st["remaining"])
        amt_lo, amt_hi = cfg["amount_range"]
        for _ in range(n):
            overrides = {}
            if rng.random() < cfg["ip_mismatch_prob"]:
                overrides["ip_country"] = foreign_country(rng, cardholder.home_country)
            records.append(
                make_transaction(
                    card, cardholder, now, rng,
                    amount=round(float(rng.uniform(amt_lo, amt_hi)), 2),
                    channel=str(rng.choice(cfg["channels"])),
                    merchant_category=str(rng.choice(cfg["merchant_categories"])),
                    is_fraud=True,
                    scenario=self.name,
                    attack_id=attack.attack_id,
                    **overrides,
                )
            )
        st["remaining"] -= n
        if st["remaining"] <= 0:
            self.end_attack(attack, card, cardholder)
        return records
