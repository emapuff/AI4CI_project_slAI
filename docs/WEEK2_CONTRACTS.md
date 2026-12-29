# Week 2 contracts: data, labels and features (proposal v0.2)

**From:** Anca. **For:** Clementina (online stream processor) and Ema (ingestion and storage).
**Branch:** `anca_offline_etl`.

My Week 2 task, the leakage-free offline ETL, is built and tested on this branch. It reads the
same data your parts will produce and computes the same features Clementina's processor has to
compute. To avoid rework later, this file writes down what the ETL expects. If something here does
not work for your part, tell me and we change it now, before either of us builds more on it.

Nothing here is decided for you. Sections 6 and 7 say what your part must deliver so that the
pieces fit; how you build it is up to you. Open decisions are in section 10.

v0.2 follows an independent review of v0.1: arrival order is now one explicit sequence, unknown
values are `None` instead of `False`, the maturity window covers the longest report delay, the
training file holds only labelled rows, and Ema's schema is stricter.

---

## 1. How the Week 2 pieces fit

```
simulator (Week 1)
  |-- transactions.raw  -----+
  |-- user.context.events ---+--> [Ema] ingestion: validate, DLQ, dedupe, normalise
  |-- ground truth (hidden)  |          |
  '-- labels (delayed)       |          v
                             |    [Ema] storage (PostgreSQL and/or Parquet, section 6)
                             |          |
                             |          v
                             |    [Anca] offline ETL --> training table --> model (Week 3)
                             |
                             '--> events.validated (merged by ingest_seq, keyed by card_id)
                                        --> [Clementina] per-card state, live features
                                        --> scoring and routing (Week 3)
```

- **Online** (Clementina): computes the features of a payment *while it happens*, so it can be
  scored in under 300 ms.
- **Offline** (Anca): computes the same features *later, from the stored history*, for every past
  payment, and joins the answer (fraud or not) that arrived later. This is the training data.
- Both must give the same feature values for the same payment. Otherwise the model is trained on
  one thing and scored on another (section 5).

## 2. Stream records: `ingest_time` and `ingest_seq`

The records are the ones the engine writes (`simulator/transactions.py`,
`simulator/context_stream.py`). Two fields are new on this branch:

| Field | Meaning |
|---|---|
| `event_time` | When it happened. Already there. |
| `ingest_time` | **New.** When it arrived, in simulated time. Equal to `event_time` for most records. A late record keeps its old `event_time` and gets a later `ingest_time`. |
| `ingest_seq` | **New.** Position in the arrival order: 1, 2, 3, ... over both streams, no gaps. It orders records that arrive in the same instant, like a stream offset. |

**Why they are needed.** A context event that happened at 09:58 but arrived at 10:07 was not known
at 10:00. With only `event_time` there is no way to see that, so the ETL would use it for a 10:00
payment, which is leakage. The ETL refuses data without `ingest_time`.

**Who sets them.** The engine, when it writes a record (`simulator/engine.py`, `_emit_records`).
The simulator runs faster than real time (`mode: fast`), so only the engine knows the simulated
arrival time. Within one simulated step the engine emits that step's context events before its
transactions (section 4). Records still delayed when the run ends are written afterwards at their
own arrival time (`drain_delayed`), so the >24-hour-late context events now really appear.

**Ema:** ingestion keeps `ingest_time` and `ingest_seq` as received and never rewrites them. It
can add its own wall-clock `received_at` for monitoring; the ETL does not use it.

Transaction record:

```json
{"stream": "transactions.raw", "event_id": "txn_e79d868f",
 "event_time": "2026-12-14T00:00:04.000Z", "ingest_time": "2026-12-14T00:00:04.000Z", "ingest_seq": 17,
 "user_id": "user_002349", "card_id": "card_002975", "card_type": "debit",
 "amount": 106.99, "currency": "EUR", "channel": "R", "merchant_category": "digital_goods",
 "merchant_id": "mch_3f23e6", "billing_country": "FR", "shipping_country": "FR",
 "ip_country": "FR", "device_hash": null, "email_domain": "gmail.com"}
```

Context event record:

```json
{"stream": "user.context.events", "event_id": "ctx_2f337655",
 "event_time": "2026-12-14T00:00:07.000Z", "ingest_time": "2026-12-14T00:00:07.000Z", "ingest_seq": 40,
 "card_id": "card_011131", "user_id": "user_008923", "event_type": "session",
 "vpn_proxy": false, "vpn_proxy_source": null, "new_device": false,
 "device_first_seen": null, "login_anomaly": false}
```

The full field rules (types, required, allowed values) are in section 6. All timestamps are UTC,
ISO 8601 with milliseconds and `Z`.

Still open (from Week 1): these transaction fields differ from the example in
"Data Sources - updated.docx". The ETL follows the engine. If the team changes the schema, only the
mismatch features in `etl/features.py` change.

## 3. Labels: the answers that arrive later

A label says what a transaction turned out to be, and when that became known.

```json
{"label_id": "lbl_ed7712c42e", "event_id": "txn_3f85cacd", "card_id": "card_001588",
 "label": "fraud", "label_source": "fraud_report", "label_time": "2026-12-15T09:50:13.286Z"}
```

| `label_source` | `label` | Who produces it | File | When |
|---|---|---|---|---|
| `fraud_report` | `fraud` | `simulator/labels.py` (Anca, this branch) | `labels.fraud_report.jsonl` | 1 hour to 30 days later (median 3 days). One report covers a whole attack. 85% of attacks are reported. |
| `alert_reply` | `legit` (user confirmed) or `fraud` ("not me") | **Clementina, Week 4** (simulated user) | `labels.alerts.jsonl` | 2–30 simulated seconds after `ALERT_USER` (configurable) |
| `alert_timeout` | `uncertain` | **Clementina, Week 4** | same | When the alert timer runs out |

These are the new names for "OTP confirmations and chargebacks" in the timetable (the updated team
doc replaced OTP and freeze with alerts). Each producer writes its own `labels.*.jsonl` file, and
the ETL reads all of them, so no producer overwrites another's labels. T20 also stores alert replies
in the existing `decisions` table, resolved alert labels in `labels`, and wrong-cancellation tickets
in `support_tickets`; the JSONL outputs remain available for ETL.

How the ETL turns labels into a training label, using only labels with `label_time <= as_of`:

1. **fraud** if any known label says fraud. A fraud report is final; a later "it was me" does not
   undo it.
2. else **legit** if the user confirmed an alert.
3. else **uncertain** if the alert timed out (team doc: a timeout is not proof of fraud).
4. else **legit (matured)** if the payment is older than 30 days (`etl.label_maturity_days`) with
   no report. 30 days is the longest report delay, so a reported fraud is never first exported as
   legitimate; a test checks this.
5. else **pending**: the answer is not known yet.

Only `fraud` and `legit` rows go into the training file. `uncertain` and `pending` rows are kept in
a separate snapshot file (section 8).

Fraud that is never reported (about 15% of attacks) ends up as `legit`. That is realistic label
noise, and the Week 3 evaluation should measure its effect. `ground_truth.jsonl` stays available
as the hidden oracle for evaluation only, never as a training label.

**Clementina, Week 4:** the engine already decides alert outcomes in `apply_decision` and
`_expire_alerts`. If those outcomes are written as label records in this layout, the ETL picks
them up with no change.

## 4. The point-in-time rule (what "leakage-free" means)

Records are taken in **arrival order**: by `ingest_time`, then `ingest_seq`. A payment is scored
when it arrives, at `T` = its `ingest_time`. Its features use only records of the same card that
arrived **before it** in that order. Every window ("last 10 minutes", "last hour") is measured on
`event_time`, back from `T`. Labels are joined separately, and only if `label_time <= as_of`,
where `as_of` is the moment the training table is built.

Example, card 17:

| Record | event_time | ingest_time | Counts for the 10:00 payment? |
|---|---|---|---|
| payment 20 EUR | 09:50 | 09:50 | yes |
| new device (late) | 09:58 | 10:07 | **no**, it had not arrived |
| **payment 900 EUR** | 10:00 | 10:00 | (the one being scored) |
| payment 800 EUR | 10:02 | 10:02 | **no**, future |
| fraud report | | label_time next week | only as the label, never as a feature |

**Same simulated second.** The engine emits a step's context events before its transactions, so a
login or device event generated in the same second as a purchase counts for that purchase. This
models the session (login, device, VPN) that leads up to the purchase. The context stream draws
these events with higher rates for fraudulent payments, which is the signal the Data Sources doc
asks for (VPN on 7.8% of legitimate payments against 16.2% of fraudulent ones).

This is an assumption, and the team should confirm it (section 10, question 1): it holds only if,
in the real system, the session data reaches the processor before the payment is scored. If the
answer is no, change the order in `SimulationEngine._arrival_order` (one line) and the ETL and the
processor follow automatically through `ingest_seq`; the same-second context then only counts for
later payments.

## 5. Shared feature list

The definitions live in code, `etl/features.py` (`FEATURE_SPEC`, `FEATURE_VERSION = "2"`,
`FeatureBuilder`), and this table is printed from it (`python -m etl.features`).

**Unknown is `None`, never `False` or 0:** no history yet, a missing country field, or no context
event in the window. The team doc says missing context is "unknown", not a sign of risk, and the
model must not read it as a sign of safety either. `ctx_observed_1h` says whether any context was
seen, so "no VPN seen" (`False`) and "no context at all" (`None`) stay different.

| Feature | Type | Definition |
|---|---|---|
| `amount` | float | Amount of this transaction. |
| `hour_of_day` | int | UTC hour of this transaction's event_time (0-23). |
| `channel` | str | Channel code of this transaction (W/H/C/S/R). |
| `merchant_category` | str | Merchant category of this transaction. |
| `ip_country_mismatch` | bool or None | ip_country differs from billing_country; None if either is missing. |
| `shipping_country_mismatch` | bool or None | shipping_country differs from billing_country; None if either is missing. |
| `txn_count_10m` | int | Earlier-arrived transactions on the card with event_time in (T-10m, T]. |
| `txn_count_1h` | int | Same, window 1 hour. |
| `txn_count_24h` | int | Same, window 24 hours. |
| `amount_sum_1h` | float | Sum of amounts of those transactions, window 1 hour. |
| `amount_sum_24h` | float | Same, window 24 hours. |
| `distinct_merchants_1h` | int | Distinct merchant_id among those transactions, window 1 hour. |
| `seconds_since_last_txn` | float or None | T minus the latest event_time of an earlier-arrived transaction on the card; None if none. |
| `card_amount_mean` | float or None | Mean amount of all earlier-arrived transactions on the card; None if none. |
| `amount_to_card_mean` | float or None | amount / card_amount_mean; None if no history. |
| `device_new_for_card` | bool or None | device_hash never seen on an earlier-arrived transaction of the card; None if no history or no device_hash. |
| `ctx_observed_1h` | bool | At least one earlier-arrived context event on the card with event_time in (T-1h, T]. |
| `ctx_vpn_proxy_1h` | bool or None | One of those context events has vpn_proxy=true; None if ctx_observed_1h is false. |
| `ctx_new_device_1h` | bool or None | Same for new_device. |
| `ctx_login_anomaly_1h` | bool or None | Same for login_anomaly. |
| `ctx_events_24h` | int | Earlier-arrived context events on the card with event_time in (T-24h, T]. |
| `seconds_since_last_context` | float or None | Age of the last known context event (T minus its event_time); None if none. |
| `seconds_since_new_device` | float or None | T minus the latest device_first_seen of a new-device event; None if none. |

These cover the processor's task line in the timetable: transaction velocity (`txn_count_*`,
`amount_sum_*`), last known context and its age (`seconds_since_last_context`), and recent device
changes (`device_new_for_card`, `ctx_new_device_1h`, `seconds_since_new_device`). GPS was dropped
in the updated team doc, so there is no location feature. Adding or changing a feature means
changing `etl/features.py` once and raising `FEATURE_VERSION`; both sides get it.

## 6. What Ema's part needs to provide

### Field rules (validation)

Transactions (`transactions.raw`):

| Field | Type | Required | Rule |
|---|---|---|---|
| `event_id` | string | yes | unique per record |
| `event_time`, `ingest_time` | UTC timestamp | yes | `event_time <= ingest_time` |
| `ingest_seq` | integer | yes | > 0, unique |
| `user_id`, `card_id` | string | yes | |
| `card_type` | string | yes | `debit` or `credit` |
| `amount` | number | yes | > 0 |
| `currency` | string | yes | 3 letters |
| `channel` | string | yes | one of `W H C S R` |
| `merchant_category`, `merchant_id` | string | yes | |
| `billing_country`, `shipping_country`, `ip_country` | string | no | 2 letters; **null stays null** (unknown), never filled with a default |
| `device_hash`, `email_domain` | string | no | null stays null |

Context events (`user.context.events`):

| Field | Type | Required | Rule |
|---|---|---|---|
| `event_id`, `user_id`, `card_id` | string | yes | |
| `event_time`, `ingest_time`, `ingest_seq` | as above | yes | as above |
| `event_type` | string | yes | `session`, `vpn_proxy`, `new_device` or `login_anomaly` |
| `vpn_proxy`, `new_device`, `login_anomaly` | boolean | yes | |
| `vpn_proxy_source` | string | no | `synthetic`, `ieee` or null; set only when `vpn_proxy` is true |
| `device_first_seen` | UTC timestamp | no | set only when `new_device` is true |

Labels: as in section 3. `label` and `label_source` must be one of the listed values, and
`event_id` must be a known transaction (a label for an unknown transaction goes to the DLQ).

### DLQ and duplicates

- A record that breaks a rule goes to the DLQ as
  `{received_at, stream, reason_code, error, raw_record}` with `reason_code` one of
  `missing_field`, `bad_type`, `bad_value`, `event_after_ingest`, `duplicate_conflict`.
- Same `event_id` again with identical content: a duplicate. Drop it and count it.
- Same `event_id` with different content: keep the first arrival (lowest `ingest_seq`), send the
  other to the DLQ with `duplicate_conflict`. The ETL also keeps the first arrival
  (`etl.loader.dedupe`).
- **Late records are valid.** Store them with their original `event_time`; don't drop them and
  don't change their time.

### Storage

This is a team decision (section 10). The timetable gives Ema raw Parquet files; the updated team
doc (unaccepted tracked changes) puts everything in PostgreSQL. The ETL can read either:

- **Parquet** (works now, needs `pyarrow`): one folder per table, `transactions/`,
  `context_events/`, `labels/`, with any partitioning such as `date=2026-12-14/part-0.parquet`.
  Partition by `ingest_time` date rather than `event_time` date, so a late record lands in the
  day it arrived and a day's partition is final once the day is over.
- **PostgreSQL**: the tables below. Reading them needs only a new branch in `load_table`
  (`etl/loader.py`), about 10 lines, once Ema's database exists.

```sql
CREATE TABLE transactions_raw (
    event_id          TEXT PRIMARY KEY,
    event_time        TIMESTAMPTZ NOT NULL,
    ingest_time       TIMESTAMPTZ NOT NULL,
    ingest_seq        BIGINT NOT NULL UNIQUE,
    user_id           TEXT NOT NULL,
    card_id           TEXT NOT NULL,
    card_type         TEXT NOT NULL CHECK (card_type IN ('debit', 'credit')),
    amount            NUMERIC(12, 2) NOT NULL CHECK (amount > 0),
    currency          CHAR(3) NOT NULL,
    channel           TEXT NOT NULL CHECK (channel IN ('W', 'H', 'C', 'S', 'R')),
    merchant_category TEXT NOT NULL,
    merchant_id       TEXT NOT NULL,
    billing_country   CHAR(2),
    shipping_country  CHAR(2),
    ip_country        CHAR(2),
    device_hash       TEXT,
    email_domain      TEXT,
    CHECK (event_time <= ingest_time)
);
CREATE INDEX ON transactions_raw (card_id, ingest_seq);

CREATE TABLE user_context_events (
    event_id          TEXT PRIMARY KEY,
    event_time        TIMESTAMPTZ NOT NULL,
    ingest_time       TIMESTAMPTZ NOT NULL,
    ingest_seq        BIGINT NOT NULL UNIQUE,
    user_id           TEXT NOT NULL,
    card_id           TEXT NOT NULL,
    event_type        TEXT NOT NULL CHECK (event_type IN ('session', 'vpn_proxy', 'new_device', 'login_anomaly')),
    vpn_proxy         BOOLEAN NOT NULL,
    vpn_proxy_source  TEXT CHECK (vpn_proxy_source IN ('synthetic', 'ieee')),
    new_device        BOOLEAN NOT NULL,
    device_first_seen TIMESTAMPTZ,
    login_anomaly     BOOLEAN NOT NULL,
    CHECK (event_time <= ingest_time)
);
CREATE INDEX ON user_context_events (card_id, ingest_seq);

CREATE TABLE labels (
    label_id     TEXT PRIMARY KEY,
    event_id     TEXT NOT NULL REFERENCES transactions_raw (event_id),
    card_id      TEXT NOT NULL,
    label        TEXT NOT NULL CHECK (label IN ('fraud', 'legit', 'uncertain')),
    label_source TEXT NOT NULL CHECK (label_source IN ('fraud_report', 'alert_reply', 'alert_timeout')),
    label_time   TIMESTAMPTZ NOT NULL
);
CREATE INDEX ON labels (event_id);
```

## 7. What Clementina's online processor needs to do

The timetable asks for per-card state, joining both streams per card in sliding windows, and
tolerating late and out-of-order records. `etl/features.py` contains this as `FeatureBuilder`:
per-card state, windows on `event_time`, late records counted from when they arrive.

For the Redpanda path, ingestion publishes accepted transaction and context events together to
`events.validated`. Records are sorted by the shared `ingest_seq` and keyed by `card_id`, so both
streams for a card are delivered in one partition in source arrival order. The payload retains the
original `stream` field; the processor can pass each record directly to `FeatureBuilder.process`.
The Kafka source buffers records across polls and releases them only when all preceding sequence
numbers are present. It checkpoints the last sink-flushed sequence in PostgreSQL before committing
Kafka offsets; an unresolved gap or a record without a usable sequence blocks offset commits rather
than silently changing arrival order.

Suggestion, your call:

- **Reuse `FeatureBuilder`** in the processor. Call `process(record)` for each record in arrival
  order (`ingest_time`, then `ingest_seq`). It returns a feature row for each transaction and
  updates the state. Your work is then reading the streams, keeping it fast enough, and handing
  the rows to scoring.
- **Or write your own state**, faster if needed (the engine already loops over every cardholder
  each step, so speed will matter). Then keep the definitions from section 5 and the rule from
  section 4, and run `test_features_match_an_independent_reference` and
  `test_offline_replay_equals_step_by_step_processing` (`tests/test_etl.py`) against your
  processor instead of `FeatureBuilder`.

What the tests prove:

- `test_features_match_an_independent_reference` recomputes the features of every payment in a
  real engine run by brute force (filter all records by arrival order, then count), without
  `FeatureBuilder`. This checks the rules themselves.
- `test_future_records_do_not_change_past_rows` cuts the history at a moment T and checks that no
  row scored before T changes.
- `test_offline_replay_equals_step_by_step_processing` feeds the engine's records step by step,
  as a live processor would, and checks that rebuilding from the stored files gives the same
  values. It checks the stored arrival stamps, not the feature rules.

## 8. Runbook

Set up (once):

```
python -m venv .venv
.venv\Scripts\activate            (Windows; on Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
pip install pyarrow                (only for Parquet input or output)
```

Run everything (simulate, delayed labels, training table) into `out_week2/`:

```
python -m etl.demo --minutes 120 --cardholders 10000 --fraud-rate 0.03
```

Run the steps one by one on an existing engine run in `out/`:

```
python -m simulator.labels --input out
python -m etl.pipeline --input out --as-of 2027-02-15T00:00:00Z --output out/training.csv
```

`--as-of` is "build the table as it would have been on that date". Use the end of the run plus 30
days to have every report in; use an earlier date to see which labels are still `pending`.
The pipeline writes three files:

| File | Contents |
|---|---|
| `training.csv` | trainable rows only (`fraud` / `legit`), with `is_fraud` 1 / 0 |
| `training.snapshot.csv` | every row, including `pending` and `uncertain`, for checking |
| `training.manifest.json` | `as_of`, maturity, feature version and names, row and label counts |

`--output` can end in `.csv`, `.jsonl` or `.parquet`.

Tests:

```
python -m pytest tests
```

Example output of the demo above (2 simulated hours, 10,000 cardholders, 3% fraud): 3,441
transactions, 103 fraudulent, 71 of them labelled `fraud` by a report; the other 32 belong to
attacks nobody reported. Fraud rows average 5.9 earlier payments in the last 10 minutes against
0.03 for legitimate ones. Context was seen in the last hour for 62% of fraud rows and 14% of
legitimate ones, and a login anomaly for 51% against 4%.

## 9. Changes in shared files on this branch

- `simulator/engine.py` (Clementina's): `_emit_records` adds `ingest_time` and `ingest_seq`;
  `_arrival_order` emits a step's context events before its transactions; `run` calls the new
  `drain_delayed` so records delayed past the end are written. All her tests pass.
- `config/simulator.yaml`: new `labels:` and `etl:` sections.
- `tests/test_context_stream_engine.py`: expects the two new fields.

## 10. Questions for you

1. **Team:** does the session context (login, device, VPN) reach the processor before the
   payment is scored? The engine assumes yes (section 4). If not, one line changes.
2. **Clementina:** OK with the engine changes in section 9, and with writing the Week 4 alert
   outcomes as label records (section 3)?
3. **Clementina:** reuse `FeatureBuilder` in the processor, or your own state with the two tests
   from section 7?
4. **Team / Ema:** raw Parquet as in the timetable, PostgreSQL as in the updated team doc, or
   both? The ETL reads either, but the timetable and team doc should say the same thing.
5. **Ema:** do the field rules, DLQ format and tables in section 6 work for you?
6. **Team:** is a 30-day maturity window right? A shorter one gives labels sooner, but then the
   report delay in `labels:` must be shortened too, or reported fraud is first labelled legitimate.
