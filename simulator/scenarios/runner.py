"""Engine entry points for the fraud scenarios.

The engine (``simulator.engine``) takes a dict ``{scenario_name: ScenarioHandler}``
and calls each handler once per step, after normal traffic. When a decision
cancels a fraudulent transaction, the engine calls ``on_blocked`` of the handler
registered under that transaction's scenario name.

So there is one ``ScenarioRunner`` per scenario. Each one keeps its own
in-flight attacks and starts new ones so that the scenario produces about
``fraud_rate * mix[scenario]`` of the step's normal transactions.

    handlers = build_handlers(config["fraud_scenarios"])
    engine = SimulationEngine.from_config(config, scenarios=handlers, ...)
"""

from __future__ import annotations

from datetime import datetime

import numpy as np

from simulator.engine import ScenarioHandler
from simulator.models import Card, Cardholder

from .account_takeover import AccountTakeoverScenario
from .base import Attack, Scenario
from .card_testing import CardTestingScenario
from .cash_out import CashOutScenario

SCENARIO_CLASSES: dict[str, type[Scenario]] = {
    "card_testing": CardTestingScenario,
    "cash_out": CashOutScenario,
    "account_takeover": AccountTakeoverScenario,
}

DEFAULT_MIX = {"card_testing": 0.4, "cash_out": 0.3, "account_takeover": 0.3}


class ScenarioRunner:
    """Runs one scenario: starts attacks, advances them, reports blocks.

    ``mean_attack_txns`` is the mean transactions per attack over the whole
    scenario mix. Together with ``fraud_rate`` it fixes how many attacks start
    per step, so fraud is about ``fraud_rate`` of all transactions; ``mix``
    gives each scenario its share of the attacks.
    """

    def __init__(self, scenario: Scenario, mean_attack_txns: float | None = None):
        self.scenario = scenario
        self.name = scenario.name
        self.mean_attack_txns = mean_attack_txns or scenario.expected_txns()
        self.active: dict[str, Attack] = {}  # attack_id -> Attack
        self._card_ids: list[str] = []
        self._cards: dict[str, Card] = {}
        self._cardholders: dict[str, Cardholder] = {}

    # -- engine entry point ------------------------------------------------
    def generate(
        self,
        rng: np.random.Generator,
        now: datetime,
        cardholders: dict[str, Cardholder],
        cards: dict[str, Card],
        config: dict | None,
        step_transactions: list[dict],
    ) -> list[dict]:
        cfg = config or {}
        self._cards, self._cardholders = cards, cardholders
        records: list[dict] = []

        # Advance in-flight attacks.
        for attack in list(self.active.values()):
            card = cards.get(attack.card_id)
            cardholder = cardholders.get(attack.user_id)
            if card is None or cardholder is None:
                attack.finished = True
            else:
                records.extend(self.scenario.step(rng, now, attack, card, cardholder, cards))
                attack.steps_done += 1
            if attack.finished:
                self.active.pop(attack.attack_id, None)

        # Start a new attack with the probability that makes this scenario
        # produce fraud_rate * share of the normal transactions.
        if rng.random() < self._start_probability(cfg, len(step_transactions)):
            card = self._pick_card(rng, cards)
            cardholder = cardholders.get(card.user_id) if card is not None else None
            if card is not None and cardholder is not None:
                attack = self.scenario.start(rng, now, card, cardholder, cards)
                self.active[attack.attack_id] = attack
                # First step right away so a one-step attack is not empty.
                records.extend(self.scenario.step(rng, now, attack, card, cardholder, cards))
                attack.steps_done += 1
                if attack.finished:
                    self.active.pop(attack.attack_id, None)
        return records

    def on_blocked(self, attack_id: str, now: datetime) -> None:
        """Engine callback: a transaction of ``attack_id`` was cancelled."""
        attack = self.active.get(attack_id)
        if attack is None:
            return
        self.scenario.on_blocked(attack, now)
        if attack.finished:
            # Release the card and restore any account state the attack changed.
            card = self._cards.get(attack.card_id)
            cardholder = self._cardholders.get(attack.user_id)
            if card is not None and cardholder is not None:
                self.scenario.end_attack(attack, card, cardholder)
            self.active.pop(attack_id, None)

    # -- helpers -----------------------------------------------------------
    def _start_probability(self, cfg: dict, n_normal: int) -> float:
        fraud_rate = float(cfg.get("fraud_rate", 0.001))
        mix = cfg.get("mix") or DEFAULT_MIX
        total = sum(float(v) for v in mix.values()) or 1.0
        share = float(mix.get(self.name, 0.0)) / total
        attacks_per_step = fraud_rate * n_normal / self.mean_attack_txns
        return min(attacks_per_step * share, 1.0)

    def _pick_card(self, rng: np.random.Generator, cards: dict[str, Card]) -> Card | None:
        """A random active card that is not already under attack."""
        if len(self._card_ids) != len(cards):
            self._card_ids = list(cards)
        if not self._card_ids:
            return None
        for _ in range(50):
            card = cards[self._card_ids[int(rng.integers(0, len(self._card_ids)))]]
            if card.status == "active" and card.compromised_by is None:
                return card
        return None


def build_handlers(fraud_config: dict | None = None) -> dict[str, ScenarioHandler]:
    """One engine ``ScenarioHandler`` per enabled scenario.

    ``fraud_config`` is the ``fraud_scenarios:`` block of the YAML.
    """
    fraud_config = fraud_config or {}
    scenarios: dict[str, Scenario] = {}
    for name, cls in SCENARIO_CLASSES.items():
        scen_cfg = fraud_config.get(name) or {}
        if scen_cfg.get("enabled", True):
            scenarios[name] = cls(scen_cfg)

    # Mean transactions per attack over the mix of enabled scenarios.
    mix = fraud_config.get("mix") or DEFAULT_MIX
    weights = {n: float(mix.get(n, 0.0)) for n in scenarios}
    total = sum(weights.values()) or 1.0
    mean_txns = sum(weights[n] / total * scenarios[n].expected_txns() for n in scenarios)

    handlers: dict[str, ScenarioHandler] = {}
    for name, scenario in scenarios.items():
        runner = ScenarioRunner(scenario, mean_attack_txns=mean_txns or None)
        handlers[name] = ScenarioHandler(
            generate=runner.generate,
            on_blocked=runner.on_blocked,
            wants_step_transactions=True,
        )
    return handlers
