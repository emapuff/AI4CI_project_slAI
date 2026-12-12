"""T03: fraud scenarios -- card testing, cash-out, account takeover.

Each scenario is an attacker that takes over a card for a while and emits a
burst of fraudulent transactions (and, for account takeover, its own context
events). All tunable numbers live in the ``fraud_scenarios`` YAML section
(``docs/SIMULATOR_INTERFACE.md`` section 5); nothing is hard-coded in the
behaviour.

The attack patterns follow standard fraud playbooks -- the design docs name
the three scenarios but do not specify their mechanics, so the parameters are
chosen here and documented:

- **card testing**: a burst of many small transactions on one card in a short
  window, a high share declined, often followed by one larger purchase once a
  card is confirmed live.
- **cash-out**: a short sequence of high-value purchases that drains a
  compromised card quickly.
- **account takeover**: a login anomaly + new device (emitted as context
  events), optionally a changed shipping address, then high-value transactions
  from the new device in a foreign country.

Use ``build_handlers(config["fraud_scenarios"])`` to get the engine handlers.

Week 4 adaptation is stubbed: ``on_blocked`` is called by the engine when an
attack's transaction is cancelled. In Week 1 the attacker simply stops; the
hook is where "switch card / slow down" will go.
"""

from __future__ import annotations

from .account_takeover import AccountTakeoverScenario
from .base import Attack, Scenario
from .card_testing import CardTestingScenario
from .cash_out import CashOutScenario
from .runner import ScenarioRunner, build_handlers

__all__ = [
    "Attack",
    "Scenario",
    "ScenarioRunner",
    "build_handlers",
    "CardTestingScenario",
    "CashOutScenario",
    "AccountTakeoverScenario",
]
