"""Account takeover: the attacker seizes the account, then spends.

Pattern: a login anomaly and a new device appear first (emitted as context
events on every linked card, because context is account-level, interface
section 8), optionally the shipping address is changed, and then high-value
transactions go out from the new device in a foreign country.

This scenario is the one that emits its own context events. The transactions
it produces are marked ``_scenario_emits_context=True`` so the generic context
stream (T05) does not also emit background events for them and double up. The
engine removes that marker before the record is written.

It mutates account state (``current_device_hash``, ``current_ip_country``,
``shipping_address``) and restores the previous values when the attack ends
(interface section 3.2).
"""

from __future__ import annotations

from simulator.context_stream import account_context_events
from simulator.transactions import make_transaction
from simulator.utils import rng_hex

from .base import CHANNEL_WEB, Attack, Scenario, foreign_country


class AccountTakeoverScenario(Scenario):
    name = "account_takeover"

    @staticmethod
    def default_config() -> dict:
        return {
            "burst_size": [1, 4],               # high-value buys after takeover
            "amount_range": [200.0, 1800.0],
            "txns_per_step": [1, 2],
            "change_address_prob": 0.6,
            "merchant_categories": ["electronics", "digital_goods", "retail"],
            "context_config": None,             # passed to make_context_event
        }

    def start(self, rng, now, card, cardholder, cards) -> Attack:
        lo, hi = self.config["burst_size"]
        total = int(rng.integers(lo, hi + 1))
        # Snapshot account state so it can be restored.
        prev = {
            "device_hash": cardholder.current_device_hash,
            "ip_country": cardholder.current_ip_country,
            "shipping_address": cardholder.shipping_address,
        }
        new_device_hash = "dev_" + rng_hex(rng, 6)
        attacker_country = foreign_country(rng, cardholder.home_country)
        cardholder.current_device_hash = new_device_hash
        cardholder.current_ip_country = attacker_country
        changed_address = bool(rng.random() < self.config["change_address_prob"])
        if changed_address:
            cardholder.shipping_address = "attacker-controlled address"

        attack = Attack(
            attack_id=self.new_attack_id(rng),
            scenario=self.name,
            card_id=card.card_id,
            user_id=card.user_id,
            started_at=now,
            state={
                "remaining": total,
                "prev": prev,
                "new_device_hash": new_device_hash,
                "attacker_country": attacker_country,
                "takeover_emitted": False,
                "changed_address": changed_address,
            },
        )
        card.compromised_by = attack.attack_id
        return attack

    def step(self, rng, now, attack, card, cardholder, cards) -> list[dict]:
        cfg = self.config
        st = attack.state
        records: list[dict] = []

        # Step 1: emit the takeover context (login anomaly + new device + VPN),
        # on every linked card, before any transaction goes out.
        if not st["takeover_emitted"]:
            forced = {"login_anomaly": True, "new_device": True, "vpn_proxy": True}
            records.extend(
                account_context_events(
                    rng, now, cardholder, cards,
                    is_fraud_context=True,
                    config=cfg["context_config"],
                    forced=forced,
                )
            )
            st["takeover_emitted"] = True
            return records

        # Following steps: high-value transactions from the new device.
        lo, hi = cfg["txns_per_step"]
        n = min(int(rng.integers(lo, hi + 1)), st["remaining"])
        amt_lo, amt_hi = cfg["amount_range"]
        for _ in range(n):
            overrides = {
                "device_hash": st["new_device_hash"],
                "ip_country": st["attacker_country"],
            }
            if st["changed_address"]:
                overrides["shipping_country"] = st["attacker_country"]
            rec = make_transaction(
                card, cardholder, now, rng,
                amount=round(float(rng.uniform(amt_lo, amt_hi)), 2),
                channel=CHANNEL_WEB,
                merchant_category=str(rng.choice(cfg["merchant_categories"])),
                is_fraud=True,
                scenario=self.name,
                attack_id=attack.attack_id,
                **overrides,
            )
            rec["_scenario_emits_context"] = True
            records.append(rec)
        st["remaining"] -= n
        if st["remaining"] <= 0:
            self.end_attack(attack, card, cardholder)
        return records

    def expected_txns(self) -> float:
        lo, hi = self.config["burst_size"]
        return (lo + hi) / 2.0

    def end_attack(self, attack, card, cardholder) -> None:
        prev = attack.state.get("prev", {})
        cardholder.current_device_hash = prev.get("device_hash")
        cardholder.current_ip_country = prev.get("ip_country")
        cardholder.shipping_address = prev.get("shipping_address")
        super().end_attack(attack, card, cardholder)
