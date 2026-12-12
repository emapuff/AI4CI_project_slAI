# Simulator: user.context.events stream (T05)

`simulator/context_stream.py` generates the `user.context.events` stream. It plugs into the engine (`simulator/engine.py`, T02) as the context generator:

```python
from simulator.context_stream import generate
engine = SimulationEngine.from_config(cfg, context_generator=generate)
```

Signature: `generate(rng, now, cardholders, cards, config, step_transactions) -> list[dict]`. The engine calls it after normal traffic and the fraud scenarios, in the same step, so it sees that step's transactions.

## What it does
- About one event per 5-20 transactions (`context_stream.events_per_txn`), so many cards get no event.
- Signal rates follow the transaction's ground truth (`_truth.is_fraud`), legit vs fraud: VPN/proxy 7.8% / 16.2%, new device 19.4% / 29.3%, login anomaly 29.9% / 50.4%.
- An account-level event is emitted once for each card linked to the user.
- `vpn_proxy_source` (`ieee` / `synthetic`) is set only when `vpn_proxy` is true. `device_first_seen` only with `new_device`.
- About 5% of events are late (up to 10 min) and 0.2% very late (over 24 h), through `_delay_seconds`, which the engine applies. This gives the Week 2 processor late and out-of-order events to handle.
- Transactions marked `_scenario_emits_context` are skipped, because the fraud scenario (account takeover) emits its own targeted events.

All numbers are in the `context_stream:` section of `config/simulator.yaml`.

## Files
| File | Purpose |
|---|---|
| `simulator/context_stream.py` | the generator |
| `simulator/utils.py` | `iso_z`, `rng_hex`, `txn_is_fraud` (shared with the fraud scenarios) |
| `tests/test_context_stream.py` | unit tests (schema, rates, lateness, reproducibility) |
| `tests/test_context_stream_engine.py` | the generator running inside the real engine |

## Run
```bash
pip install -r requirements.txt
python -m pytest tests -q
```
