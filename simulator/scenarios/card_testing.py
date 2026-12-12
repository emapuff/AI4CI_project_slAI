"""Card testing: many small transactions in a short burst on one card.

Attackers validate stolen card numbers by charging tiny amounts, often at
online merchants, and watching which succeed. A high share is declined. Once a
card is confirmed live, a larger purchase may follow.

The declined share only drives the attack's own behaviour (the larger
follow-up happens only if at least one test charge succeeded). The stream
record has no decline field, and the engine's ground truth does not store one.
"""

from __future__ import annotations

from simulator.transactions import make_transaction

from .base import CHANNEL_WEB, Attack, Scenario


class CardTestingScenario(Scenario):
    name = "card_testing"

    @staticmethod
    def default_config() -> dict:
        return {
            "burst_size": [8, 25],          # number of test charges
            "amount_range": [0.5, 5.0],     # tiny amounts
            "declined_share": 0.7,          # most test charges fail
            "txns_per_step": [1, 3],        # charges emitted per simulated step
            "followup_purchase_prob": 0.4,  # a larger buy if a card tests live
            "followup_amount_range": [80.0, 600.0],
            "merchant_category": "digital_goods",
        }

    def expected_txns(self) -> float:
        lo, hi = self.config["burst_size"]
        return (lo + hi) / 2.0 + self.config["followup_purchase_prob"]

    def start(self, rng, now, card, cardholder, cards) -> Attack:
        lo, hi = self.config["burst_size"]
        total = int(rng.integers(lo, hi + 1))
        attack = Attack(
            attack_id=self.new_attack_id(rng),
            scenario=self.name,
            card_id=card.card_id,
            user_id=card.user_id,
            started_at=now,
            state={"remaining": total, "any_success": False, "followup_done": False},
        )
        card.compromised_by = attack.attack_id
        return attack

    def _txn(self, rng, now, attack, card, cardholder, amount):
        return make_transaction(
            card, cardholder, now, rng,
            amount=amount,
            channel=CHANNEL_WEB,
            merchant_category=self.config["merchant_category"],
            is_fraud=True,
            scenario=self.name,
            attack_id=attack.attack_id,
        )

    def step(self, rng, now, attack, card, cardholder, cards) -> list[dict]:
        cfg = self.config
        st = attack.state
        records: list[dict] = []

        if st["remaining"] > 0:
            lo, hi = cfg["txns_per_step"]
            n = min(int(rng.integers(lo, hi + 1)), st["remaining"])
            amt_lo, amt_hi = cfg["amount_range"]
            for _ in range(n):
                amount = round(float(rng.uniform(amt_lo, amt_hi)), 2)
                if rng.random() >= cfg["declined_share"]:
                    st["any_success"] = True
                records.append(self._txn(rng, now, attack, card, cardholder, amount))
            st["remaining"] -= n
            return records

        # Burst done: optional single larger purchase on a confirmed-live card.
        if st["any_success"] and not st["followup_done"] and rng.random() < cfg["followup_purchase_prob"]:
            amt_lo, amt_hi = cfg["followup_amount_range"]
            amount = round(float(rng.uniform(amt_lo, amt_hi)), 2)
            records.append(self._txn(rng, now, attack, card, cardholder, amount))
        st["followup_done"] = True
        self.end_attack(attack, card, cardholder)
        return records
