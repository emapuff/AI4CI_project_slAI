# Simulator interface (v0.2, implemented)

Status: **implemented.** This started as a proposal from Anca; Clementina's engine (`simulator/engine.py`) follows it, and the T03 / T05 modules now run inside that engine. Where the engine does something differently from the original proposal, this section says so.
Purpose: how the engine (T02, T04, Clementina) and the fraud scenarios and context stream (T03, T05, Anca) fit together.

## What the implementation looks like in practice

- **Fraud scenarios:** `build_handlers(config["fraud_scenarios"])` returns one `ScenarioHandler` per scenario (`card_testing`, `cash_out`, `account_takeover`). The engine calls `on_blocked` on the handler named in the ground truth of the cancelled transaction, so one handler per scenario is needed. The handlers set `wants_step_transactions=True` and receive the step's normal transactions as a sixth argument.
- **Context stream:** `simulator.context_stream.generate` is passed as `context_generator`.
- **Ground truth:** a record carries `_truth` (`is_fraud`, `scenario`, `attack_id`). The engine writes it to `ground_truth.jsonl` and removes every field starting with `_` before the record is written to a stream.
- **Schema:** the engine's `transactions.raw` records use `ip_country`, `shipping_country`, `email_domain`, `merchant_category`, `merchant_id` and the channel codes W/H/C/S/R. They differ from the example record in "Data Sources - updated.docx" (mismatch flags, `device{}`, `ip_address`). The team has not decided which one is the target. The scenarios only override fields of the engine schema.
- **`fraud_rate` and `mix`:** `fraud_rate` is the share of transactions that are fraud. `mix` is the share of *attacks* per scenario, so scenarios with long attacks (card testing) contribute more transactions than their share of attacks.

The rest of this file is the original proposal, kept for the reasoning behind the decisions.

## Original proposal

Anything below can still change. If the engine does it differently, the engine wins.

## 1. Who owns what

| Part | Owner | Module |
|---|---|---|
| Engine core, simulated clock, run loop | Clementina | `simulator/engine.py`, `simulator/clock.py` |
| Cardholder / card / account objects, normal profiles | Clementina | `simulator/models.py`, `simulator/profiles.py` |
| `transactions.raw` record builder (normal traffic) | Clementina | `simulator/transactions.py` |
| Fraud scenarios (card testing, cash-out, account takeover) | Anca | `simulator/scenarios/` |
| `user.context.events` stream | Anca | `simulator/context_stream.py` |
| Shared config | both, one section each | `config/simulator.yaml` |

Each module has its own test file under `tests/`.

## 2. Core objects

```python
@dataclass
class Cardholder:
    user_id: str                 # "user_001983"
    home_country: str            # "FR"
    home_city: str
    usual_device_hash: str
    usual_ip_country: str
    profile: dict                # daily/weekly rhythm, amount params (Clementina decides the content)
    card_ids: list[str]          # one user can have several cards

@dataclass
class Card:
    card_id: str                 # "card_004217"
    user_id: str
    card_type: str               # "debit" / "credit"
    status: str = "active"       # reserved, see section 7
    compromised_by: str | None = None   # scenario name while an attack is running, else None
```

The engine holds `cardholders: dict[user_id, Cardholder]` and `cards: dict[card_id, Card]` and passes both to the generators.

## 3. Run loop

- The simulated clock is in UTC and advances in fixed steps. `engine.step_seconds` in the YAML sets the step size (default 1 s).
- At each step the engine calls every registered generator with the same signature:

```python
def generate(rng, now, cardholders, cards, config) -> list[dict]:
    ...
```

- `rng`: shared `numpy.random.Generator` (see section 4)
- `now`: the current simulated time (`datetime`, UTC)
- `config`: the generator's own YAML section
- Return value: a list of records. Each record carries a `"stream"` key (`"transactions.raw"` or `"user.context.events"`), and the engine routes it to the matching stream.
- Fraud scenarios build transactions with the same builder as normal traffic: `transactions.make_transaction(card, cardholder, now, rng, **overrides)`. This way fraud and legitimate records have the identical schema, and only the values differ.
- The transaction and context record schemas are exactly the example records in `docs/Data Sources - updated.docx` (same field names and types). Neither side adds fields without telling the other.

### 3.1 Call order inside one step

The context stream needs to see the step's transactions, because its signal rates are defined per transaction (VPN on 7.8% of legitimate vs 16.2% of fraudulent transactions). So within one step the engine calls, in this order:

1. normal traffic (Clementina) -> transactions
2. fraud scenarios (Anca) -> transactions + their own context events
3. context stream (Anca), which receives the transactions from steps 1-2 through an extra argument: `generate(rng, now, cardholders, cards, config, step_transactions)`

### 3.2 Who may change shared state

- Only the engine creates cardholders and cards.
- A fraud scenario may change `card.compromised_by`, and for account takeover the cardholder's current device and shipping address (an attacker takes over the account). It records the old values so they can be restored when the attack ends.
- Nobody else writes to cardholders or cards during a step.
- The engine applies decisions (allow, alert, cancel) between steps, never during one.

### 3.3 Scale and speed

- The Data Sources doc targets about 1,000 transactions/s (peak 3,000/s). With 10,000 cardholders that would be over 8,000 transactions per card per day, which is unrealistic. Proposal: the number of cardholders comes from the target rate (around 1-2 million cardholders for 1,000/s at a few transactions per card per day), and for development we use a small population with the same per-card behaviour.
- Two run modes: `realtime` (simulated time follows the wall clock, for the live demo and stress test) and `fast` (as fast as possible, for generating training data). Set by `engine.mode`.

### 3.4 Output

- Proposal: the engine writes each stream to its own sink: a Kafka/Redpanda topic named after the stream when running in Docker Compose (T01, Ema), and JSON Lines files `out/transactions.raw.jsonl` and `out/user.context.events.jsonl` for local runs and tests.
- Records are written in **arrival order**, not event-time order. That is how late and out-of-order events reach the ingestion layer (Week 2).

### 3.5 Late and out-of-order events

- Each generator may set `record["_delay_seconds"]`. The engine holds the record back and emits it that many seconds of simulated time after its `event_time`, then removes the field.
- The context stream sets delays for context events (config `context_stream.lateness`). Clementina decides whether transactions also get small delays (the doc mentions out-of-order transactions).

### 3.6 IDs and timestamps

- `event_id`, `card_id`, `user_id` are generated from the module's RNG, not `uuid4()`, so the same seed gives the same IDs.
- All times are timezone-aware UTC `datetime` inside the code, and are converted to ISO 8601 with milliseconds and `Z` only when written.

## 4. Seed and reproducibility

- `engine.seed` in the YAML.
- The engine creates the seeds with `numpy.random.SeedSequence(seed)` and spawns one child per generator, so each module gets its own independent `Generator`. Adding a new generator then does not change the random numbers of the existing ones.
- No module calls `random` or `numpy.random` global functions.

## 5. YAML layout

```yaml
engine:
  seed: 42
  start_time: "2026-12-14T00:00:00Z"
  duration_hours: 24
  step_seconds: 1
  mode: fast            # fast | realtime (section 3.3)
  n_cardholders: 10000  # development size only, see section 3.3
  calibration:
    cis: data/calibrated/cis_calibration.yaml
    ecommerce: data/calibrated/ecommerce_calibration.yaml

cardholders:            # Clementina
  ...

fraud_scenarios:        # Anca
  fraud_rate: 0.001     # about 0.1% of transactions, from Data Sources doc
  mix: {card_testing: 0.4, cash_out: 0.3, account_takeover: 0.3}
  card_testing: {...}
  cash_out: {...}
  account_takeover: {...}

context_stream:         # Anca
  events_per_txn: [0.05, 0.2]    # one event per 5-20 transactions
  signal_rates:
    vpn_proxy:     {legit: 0.078, fraud: 0.162}
    new_device:    {legit: 0.194, fraud: 0.293}
    login_anomaly: {legit: 0.299, fraud: 0.504}
  lateness:
    late_fraction: 0.05
    max_delay_seconds: 600
    very_late_fraction: 0.002     # more than 24 h late, for the Week 2 processor
```

## 6. Fraud labels (ground truth)

- Stream records do **not** contain a fraud label, which matches the `transactions.raw` example in the Data Sources doc. Labels reach the system later, through replies to confirmation alerts and confirmed fraud reports.
- Every generator also writes one ground-truth row per record it emits to a separate simulator log (`ground_truth`, storage still open, see question 3), which only the evaluation and the delayed-label simulation use:

```python
{"event_id": "txn_7f3c9a12", "card_id": "card_004217", "is_fraud": True,
 "scenario": "card_testing",   # "card_testing" | "cash_out" | "account_takeover" | None
 "attack_id": "atk_000123"}    # groups all records of one attack
```

- Generators return this row next to the record, as `record["_truth"]`. The engine removes `_truth` before the record goes to the stream and writes it to the log instead.

## 7. Decision hook (needed in Week 4, the entry point exists from Week 1)

Action set follows the updated team doc (`Project_AI4CI_slAI_team - updated.docx`): there is no card freeze and no OTP any more. Actions are `ALLOW`, `ALERT_USER` (notify the user and start a confirmation timer) and `CANCEL`.

- Decisions come back into the engine through one call, `engine.apply_decision(event_id, action)`.
- `ALERT_USER` responses: for a legitimate transaction the simulated customer confirms, or misses the alert (asleep, no signal) so the timer runs out and the good payment is cancelled (Clementina, cardholder side). For a fraudulent transaction the attacker never confirms, and the real cardholder may reply "not me", which cancels it immediately (Anca, scenario side). The engine looks up the ground-truth row to know which side answers.
- When an attacker's transaction is cancelled, the engine calls `scenario.on_blocked(attack_id, now)`. In Week 4 the attacker reacts by moving to another card or slowing down. In Week 1 the attack just stops.
- `Card.status` stays in the object (default `"active"`) in case the team later reintroduces blocking a card, but nothing sets it for now.
- Timeouts are logged as `"uncertain"`, not as fraud, as the team doc requires.

## 8. Context events emitted by fraud scenarios

- Account takeover emits its own context events (new device, login anomaly, VPN) shortly before the fraudulent transactions, so the scenario and the stream stay consistent.
- These go through the same record format as `context_stream.py` (helper `context_stream.make_context_event(...)`), and an account-level event is emitted once for each linked card.

## Open questions for the team

1. The updated team doc dropped GPS (stream 2 is VPN/proxy, new device, login anomaly) and replaced ALLOW/CHALLENGE_OTP/FREEZE_CARD with ALLOW/ALERT_USER/CANCEL. The timetable and the tracker still say "GPS pings" and FREEZE_CARD/CHALLENGE_OTP, and the support queue no longer exists in the team doc. The Milestone 2 feedback asks for exactly this to be reconciled. Proposal: the team doc is the source of truth, and we update the timetable and tracker to match. Also, the team doc changes are still unaccepted tracked changes in the .docx. Someone should accept them so the file has one version.
2. Does the engine step in fixed time steps (as above), or does it schedule events in a priority queue? Either works for us, as long as `generate()` stays the same.
3. The team doc now stores everything in PostgreSQL (Parquet is no longer mentioned there, but tracker T08 still says Parquet). Should `ground_truth` be a PostgreSQL table (T06, Ema)? Until decided, the simulator writes it to a local file.
4. Output sink (section 3.4): which broker does Ema's Docker Compose (T01) use? Until that is set, we write JSON Lines.
5. `fraud_rate: 0.001` is the share of transactions. Scenarios start attacks so that, on average, about 0.1% of all transactions are fraud. Is that how everyone reads the doc?
6. Tooling: Python 3.11, `numpy`, `pyyaml`, `pytest`, package root `simulator/`. Any objections?
