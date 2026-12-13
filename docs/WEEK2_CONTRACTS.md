# Week 2 contracts: data, labels and features (proposal v0.1)

**From:** Anca. **For:** Clementina (online stream processor) and Ema (ingestion and storage).
**Branch:** `anca_offline_etl`.

My Week 2 task, the leakage-free offline ETL, is built and tested on this branch. It reads the
same data your parts will produce and computes the same features Clementina's processor has to
compute. To avoid rework later, this file writes down what the ETL expects. If something here does
not work for your part, tell me and we change it now, before either of us builds more on it.

Nothing here is decided for you. Sections 6 and 7 say what your part must deliver so that the
pieces fit; how you build it is up to you.

---

## 1. How the Week 2 pieces fit

```
simulator (Week 1)
  |-- transactions.raw  -----+
  |-- user.context.events ---+--> [Ema] ingestion: validate, DLQ, dedupe, normalise
  |-- ground truth (hidden)  |          |
  '-- labels (delayed)       |          v
                             |    [Ema] storage: PostgreSQL (+ Parquet?)
                             |          |
                             |          v
                             |    [Anca] offline ETL --> training table --> model (Week 3)
                             |
                             '--> [Clementina] online processor: per-card state, live features
                                        --> scoring and routing (Week 3)
```

- **Online** (Clementina): computes the features of a payment *while it happens*, so it can be
  scored in under 300 ms.
- **Offline** (Anca): computes the same features *later, from the stored history*, for every past
  payment, and joins the answer (fraud or not) that arrived later. This is the training data.
- Both must give the same feature values for the same payment. Otherwise the model is trained on
  one thing and scored on another (section 5).

## 2. Stream records and the new `ingest_time`

The records are the ones the engine writes now (`simulator/transactions.py`,
`simulator/context_stream.py`). One field is new on this branch:

| Field | Meaning |
|---|---|
| `event_time` | When it happened. Already there. |
| `ingest_time` | **New.** When it arrived. For most records it equals `event_time`. A late record keeps its old `event_time` and gets a later `ingest_time`. |

**Why it is needed.** A context event that happened at 09:58 but arrived at 10:07 was not known at
10:00. With only `event_time` there is no way to see that, so the ETL would use it for a 10:00
payment, which is leakage. The ETL refuses data without `ingest_time`.

**Who sets it.** The simulator runs faster than real time, so the engine stamps the simulated
arrival time when it writes a record (`simulator/engine.py`, `_emit_records`, about 10 lines).
**Ema:** ingestion must keep the `ingest_time` it receives and set it to the receive time only
when a record has none.

Transaction record (current engine schema):

```json
{"stream": "transactions.raw", "event_id": "txn_e79d868f",
 "event_time": "2026-12-14T00:00:04.000Z", "ingest_time": "2026-12-14T00:00:04.000Z",
 "user_id": "user_002349", "card_id": "card_002975", "card_type": "debit",
 "amount": 106.99, "currency": "EUR", "channel": "R", "merchant_category": "digital_goods",
 "merchant_id": "mch_3f23e6", "billing_country": "FR", "shipping_country": "FR",
 "ip_country": "FR", "device_hash": null, "email_domain": "gmail.com"}
```

Context event record:

```json
{"stream": "user.context.events", "event_id": "ctx_2f337655",
 "event_time": "2026-12-14T00:00:07.000Z", "ingest_time": "2026-12-14T00:00:07.000Z",
 "card_id": "card_011131", "user_id": "user_008923", "event_type": "session",
 "vpn_proxy": false, "vpn_proxy_source": null, "new_device": false,
 "device_first_seen": null, "login_anomaly": false}
```

`event_type` is one of `session`, `vpn_proxy`, `new_device`, `login_anomaly`. All timestamps are
UTC, ISO 8601 with milliseconds and `Z`.

Still open (from Week 1): these transaction fields differ from the example in
"Data Sources - updated.docx". The ETL follows the engine. If the team changes the schema, only the
mismatch features in `etl/features.py` change.

## 3. Labels: the answers that arrive later

A label says what a transaction turned out to be, and when that became known.

```json
{"label_id": "lbl_ed7712c42e", "event_id": "txn_3f85cacd", "card_id": "card_001588",
 "label": "fraud", "label_source": "fraud_report", "label_time": "2026-12-15T09:50:13.286Z"}
```

| `label_source` | `label` | Who produces it | When |
|---|---|---|---|
| `fraud_report` | `fraud` | `simulator/labels.py` (Anca, this branch) | Days to weeks later. One report covers a whole attack. 85% of attacks are reported. |
| `alert_reply` | `legit` (user confirmed) or `fraud` ("not me") | **Clementina, Week 4** (simulated user) | Minutes after `ALERT_USER` |
| `alert_timeout` | `uncertain` | **Clementina, Week 4** | When the alert timer runs out |

These are the new names for "OTP confirmations and chargebacks" in the timetable (the updated team
doc replaced OTP and freeze with alerts).

- Legitimate payments get **no** label record. The ETL counts a payment as `legit` once it is
  older than 30 days (`etl.label_maturity_days`) with no fraud report.
- A payment whose answer is not known yet is `pending`. It is left out of training. It is *not*
  counted as legitimate.
- A timeout stays `uncertain` (team doc: a timeout is not proof of fraud).
- If one payment has several definite labels, the latest one wins.
- Fraud that is never reported ends up as `legit`. That is realistic label noise, and the
  evaluation (Week 3) should know about it. `ground_truth.jsonl` stays available as the hidden
  oracle for evaluation only, never as a training label.

**Clementina, Week 4:** the engine already decides alert outcomes in `apply_decision` and
`_expire_alerts`. If those outcomes are written as label records in this layout (for example to
`labels.jsonl` with the engine's other files), the ETL picks them up with no change.

## 4. The point-in-time rule (what "leakage-free" means)

A payment is scored at `T` = its `ingest_time`, the moment it arrived. Its features may use only:

1. **transactions** of the same card with `ingest_time < T` (arrived earlier; the payment itself
   and other payments arriving in the same instant do not count),
2. **context events** of the same card with `ingest_time <= T` (arrived by then; one arriving in
   the same instant counts, because the device or login change happens just before the purchase
   and the simulator emits both in the same step).

Every window ("last 10 minutes", "last hour") is measured on `event_time`, back from `T`.
Labels are joined separately, and only if `label_time <= as_of`, where `as_of` is the moment the
training table is built.

Example, card 17:

| Record | event_time | ingest_time | Counts for the 10:00 payment? |
|---|---|---|---|
| payment 20 EUR | 09:50 | 09:50 | yes |
| new device (late) | 09:58 | 10:07 | **no**, it had not arrived |
| **payment 900 EUR** | 10:00 | 10:00 | (the one being scored) |
| payment 800 EUR | 10:02 | 10:02 | **no**, future |
| fraud report | | label_time next week | only as the label, never as a feature |

## 5. Shared feature list

The definitions live in code, `etl/features.py` (`FEATURE_SPEC` and `FeatureBuilder`), and this
table is printed from it (`python -m etl.features`). `None` means unknown (no history yet), not 0.

| Feature | Type | Definition |
|---|---|---|
| `amount` | float | Amount of this transaction. |
| `hour_of_day` | int | UTC hour of this transaction's event_time (0-23). |
| `channel` | str | Channel code of this transaction (W/H/C/S/R). |
| `merchant_category` | str | Merchant category of this transaction. |
| `ip_country_mismatch` | bool | ip_country differs from billing_country. |
| `shipping_country_mismatch` | bool | shipping_country differs from billing_country. |
| `txn_count_10m` | int | Earlier transactions on the card with event_time in (T-10m, T]. |
| `txn_count_1h` | int | Same, window 1 hour. |
| `txn_count_24h` | int | Same, window 24 hours. |
| `amount_sum_1h` | float | Sum of amounts of those transactions, window 1 hour. |
| `amount_sum_24h` | float | Same, window 24 hours. |
| `distinct_merchants_1h` | int | Distinct merchant_id among those transactions, window 1 hour. |
| `seconds_since_last_txn` | float or None | T minus the latest event_time of an earlier transaction on the card; None if none. |
| `card_amount_mean` | float or None | Mean amount of all earlier transactions on the card; None if none. |
| `amount_to_card_mean` | float or None | amount / card_amount_mean; None if no history. |
| `device_new_for_card` | bool or None | device_hash never seen on an earlier transaction of the card; None if no history. |
| `ctx_vpn_proxy_1h` | bool | A context event with vpn_proxy=true, event_time in (T-1h, T]. |
| `ctx_new_device_1h` | bool | A context event with new_device=true, event_time in (T-1h, T]. |
| `ctx_login_anomaly_1h` | bool | A context event with login_anomaly=true, event_time in (T-1h, T]. |
| `ctx_events_24h` | int | Context events on the card with event_time in (T-24h, T]. |
| `seconds_since_last_context` | float or None | Age of the last known context event (T minus its event_time); None if none. |
| `seconds_since_new_device` | float or None | T minus the latest device_first_seen of a new-device event; None if none. |

These cover the processor's task line in the timetable: transaction velocity (`txn_count_*`,
`amount_sum_*`), last known context and its age (`seconds_since_last_context`), and recent device
changes (`device_new_for_card`, `ctx_new_device_1h`, `seconds_since_new_device`). GPS was dropped
in the updated team doc, so there is no location feature. Adding a feature means adding it in
`etl/features.py` once; both sides get it.

## 6. What Ema's part needs to provide

**Ingestion (validate, DLQ, dedupe, normalise):**

- Required fields: transactions need `event_id`, `event_time`, `card_id`, `user_id`, `amount`;
  context events need `event_id`, `event_time`, `card_id`, `user_id`, `event_type`. A record
  missing one, or with an unparsable time, goes to the DLQ.
- **Keep `ingest_time`** from the record. Set it to the receive time only if it is missing.
- **Keep late records.** A late record is valid data. It is stored with its original `event_time`.
  Don't drop it and don't "fix" its time.
- Duplicates: same `event_id` again means a duplicate. Keep the first arrival (smallest
  `ingest_time`). The ETL does the same as a safety net (`etl.loader.dedupe`).
- Normalise: timestamps to UTC, `amount` to a number, flags to booleans.

**Storage.** My proposal is PostgreSQL as the single source; Parquet only for frozen snapshots
(the ETL already writes its training table to Parquet or CSV itself). If the team keeps raw
Parquet files as in the timetable, the layout below works for the ETL too.

```sql
CREATE TABLE transactions_raw (
    event_id          TEXT PRIMARY KEY,
    event_time        TIMESTAMPTZ NOT NULL,
    ingest_time       TIMESTAMPTZ NOT NULL,
    user_id           TEXT NOT NULL,
    card_id           TEXT NOT NULL,
    card_type         TEXT,
    amount            NUMERIC(12, 2) NOT NULL,
    currency          TEXT,
    channel           TEXT,
    merchant_category TEXT,
    merchant_id       TEXT,
    billing_country   TEXT,
    shipping_country  TEXT,
    ip_country        TEXT,
    device_hash       TEXT,
    email_domain      TEXT
);
CREATE INDEX ON transactions_raw (card_id, ingest_time);

CREATE TABLE user_context_events (
    event_id          TEXT PRIMARY KEY,
    event_time        TIMESTAMPTZ NOT NULL,
    ingest_time       TIMESTAMPTZ NOT NULL,
    user_id           TEXT NOT NULL,
    card_id           TEXT NOT NULL,
    event_type        TEXT NOT NULL,
    vpn_proxy         BOOLEAN NOT NULL DEFAULT FALSE,
    vpn_proxy_source  TEXT,
    new_device        BOOLEAN NOT NULL DEFAULT FALSE,
    device_first_seen TIMESTAMPTZ,
    login_anomaly     BOOLEAN NOT NULL DEFAULT FALSE
);
CREATE INDEX ON user_context_events (card_id, ingest_time);

CREATE TABLE labels (
    label_id     TEXT PRIMARY KEY,
    event_id     TEXT NOT NULL,          -- the transaction it is about
    card_id      TEXT NOT NULL,
    label        TEXT NOT NULL CHECK (label IN ('fraud', 'legit', 'uncertain')),
    label_source TEXT NOT NULL CHECK (label_source IN ('fraud_report', 'alert_reply', 'alert_timeout')),
    label_time   TIMESTAMPTZ NOT NULL
);
CREATE INDEX ON labels (event_id);
```

Parquet, if used: one folder per table (`transactions/`, `context_events/`, `labels/`), one file
per day of `event_time` (`date=2026-12-14/part-0.parquet`), the same columns and types as above.

**What changes on my side when your storage exists:** only `load_table` in `etl/loader.py`
(about 10 lines for a PostgreSQL `SELECT`). The rest of the ETL stays the same.

## 7. What Clementina's online processor needs to do

The timetable asks for per-card state, joining both streams per card in sliding windows, and
tolerating late and out-of-order records. `etl/features.py` already contains this as
`FeatureBuilder`: per-card state, windows on `event_time`, late records counted from when they
arrive. A test (`test_offline_replay_equals_online_processing`) runs the engine step by step, feeds
each step's records to a live `FeatureBuilder`, and checks that the offline ETL gives identical
values for every payment.

Suggestion, your call:

- **Reuse `FeatureBuilder`** in the processor. Call `process_batch(records, arrival_time)` with the
  records that arrive in each step. It returns one feature row per transaction. Your work is then
  reading the streams, keeping it fast enough, and handing the rows to scoring.
- **Or write your own state**, faster if needed (the engine already loops over every cardholder
  each step, so speed will matter). Then keep the definitions from section 5 and the rule from
  section 4, and run the parity test against your processor instead of `FeatureBuilder`.

Either way, inside one arrival batch apply context events first, then score the transactions, then
add them to the state. That is how the same-instant rule in section 4 works.

## 8. Runbook

Set up (once):

```
python -m venv .venv
.venv\Scripts\activate            (Windows; on Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

Run everything (simulate, delayed labels, training table) into `out_week2/`:

```
python -m etl.demo --minutes 120 --cardholders 10000 --fraud-rate 0.03
```

Run the steps one by one on an existing engine run in `out/`:

```
python -m simulator.labels --input out
python -m etl.pipeline --input out --as-of 2027-01-15T00:00:00Z --output out/training.csv
```

`--as-of` is "build the table as it would have been on that date". Use the end of the run plus 30
days to have all reports in; use an earlier date to see which labels are still `pending`.
`--output` can end in `.csv`, `.jsonl` or `.parquet` (Parquet needs `pip install pyarrow`).

Tests:

```
python -m pytest tests
```

Example output of the demo above (2 simulated hours, 10,000 cardholders, 3% fraud): 3,441
transactions, 103 fraudulent, 71 of them labelled `fraud` by a report; the others reported none.
Fraud rows average 5.3 earlier transactions in the last 10 minutes against 0.03 for legitimate
ones, and 50% have a login anomaly in the last hour against 4%.

## 9. Changes in shared files on this branch

- `simulator/engine.py` (Clementina's): `_emit_records` adds `ingest_time`. Nothing else changes;
  all existing tests pass.
- `config/simulator.yaml`: new `labels:` and `etl:` sections.
- `tests/test_context_stream_engine.py`: expects the new field.

## 10. Questions for you

1. **Clementina:** OK with `ingest_time` in the engine, and with writing the Week 4 alert outcomes
   as label records (section 3)?
2. **Clementina:** reuse `FeatureBuilder` in the processor, or your own state with the parity test?
3. **Ema:** PostgreSQL only, or PostgreSQL plus raw Parquet? Are the tables in section 6 fine?
4. **Ema:** does ingestion keep `ingest_time` as described in section 6?
5. **Team:** is a 30-day maturity window right? A shorter one gives labels sooner but labels more
   late-reported fraud as legitimate.
