# Fraud scenarios (T03)

Three attacker behaviours for the simulator: card testing, cash-out and account takeover. They plug into the engine (`simulator/engine.py`) as scenario handlers:

```python
from simulator.scenarios import build_handlers
engine = SimulationEngine.from_config(cfg, scenarios=build_handlers(cfg["fraud_scenarios"]))
```

`build_handlers` returns one handler per enabled scenario. A handler starts attacks, advances the running ones each step, and passes `on_blocked(attack_id, time)` to its attackers when the engine cancels one of their transactions. The mechanics are not in the design docs, so the parameters are chosen here and are all in the `fraud_scenarios:` section of `config/simulator.yaml`.

| Scenario | Behaviour |
|---|---|
| `card_testing` | burst of 8-25 small charges (0.5-5 EUR) on one card, about 70% would be declined, then with 40% probability one larger purchase if a charge went through |
| `cash_out` | 2-6 high-value purchases (400-2500 EUR), channels POS / web / mobile, half with a foreign IP |
| `account_takeover` | first a login anomaly + new device + VPN context event on every card of the user, then 1-4 purchases (200-1800 EUR) from the new device in a foreign country, shipping country changed with 60% probability |

## Rules
- Fraud is about `fraud_rate` of all transactions. `mix` is the share of attacks per scenario.
- An attacked card has `compromised_by` set, so normal traffic skips it until the attack ends or is blocked.
- Account takeover changes `current_device_hash`, `current_ip_country` and `shipping_address` of the cardholder and restores them at the end or when it is blocked.
- Records carry `_truth` (`is_fraud`, `scenario`, `attack_id`). The engine moves it to `ground_truth.jsonl` and removes every `_` field from the streams.
- Week 4: `Scenario.on_blocked` currently stops the attack. This is where "switch card / slow down" goes.

## Run
```bash
pip install -r requirements.txt
python -m pytest tests -q
```
