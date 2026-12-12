"""Scenario framework shared by the three fraud scenarios.

A ``Scenario`` is a factory that starts ``Attack`` instances. An ``Attack`` is
one in-flight attack against one card: it holds its own state (how many steps
it has run, whether it was blocked) and yields transactions/context events step
by step until it is finished.

The engine drives each scenario through a ``ScenarioRunner`` (``runner.py``).
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np

from simulator.models import Card, Cardholder
from simulator.transactions import FOREIGN_COUNTRIES
from simulator.utils import rng_hex

# Channel codes used by the engine's transactions (IEEE-CIS ProductCD).
CHANNEL_WEB = "W"
CHANNEL_MOBILE = "H"
CHANNEL_POS = "C"


def foreign_country(rng: np.random.Generator, home_country: str) -> str:
    """A country different from the cardholder's home country."""
    options = [c for c in FOREIGN_COUNTRIES if c != home_country]
    return str(options[int(rng.integers(0, len(options)))])


@dataclass
class Attack:
    """One in-flight attack against one card."""

    attack_id: str
    scenario: str
    card_id: str
    user_id: str
    started_at: datetime
    steps_done: int = 0
    finished: bool = False
    blocked: bool = False
    state: dict = field(default_factory=dict)


class Scenario(abc.ABC):
    """A fraud scenario: starts and advances attacks of one kind."""

    name: str = "scenario"

    def __init__(self, config: dict | None = None):
        self.config = {**self.default_config(), **(config or {})}

    @staticmethod
    def default_config() -> dict:
        return {}

    def expected_txns(self) -> float:
        """Mean number of transactions one attack produces (used to hit fraud_rate)."""
        lo, hi = self.config["burst_size"]
        return (lo + hi) / 2.0

    def new_attack_id(self, rng: np.random.Generator) -> str:
        return "atk_" + rng_hex(rng, 4)

    @abc.abstractmethod
    def start(
        self,
        rng: np.random.Generator,
        now: datetime,
        card: Card,
        cardholder: Cardholder,
        cards: dict[str, Card],
    ) -> Attack:
        """Begin an attack on ``card`` and mark it compromised."""

    @abc.abstractmethod
    def step(
        self,
        rng: np.random.Generator,
        now: datetime,
        attack: Attack,
        card: Card,
        cardholder: Cardholder,
        cards: dict[str, Card],
    ) -> list[dict]:
        """Produce this step's records; set ``attack.finished`` when done."""

    def on_blocked(self, attack: Attack, now: datetime) -> None:
        """Engine callback when a transaction of this attack is cancelled.

        Week 1: stop the attack. Week 4: switch card or slow down.
        """
        attack.blocked = True
        attack.finished = True

    def end_attack(self, attack: Attack, card: Card, cardholder: Cardholder) -> None:
        """Release the card / restore any account state the attack changed."""
        attack.finished = True
        if card.compromised_by == attack.attack_id:
            card.compromised_by = None
