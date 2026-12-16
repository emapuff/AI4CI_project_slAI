# Storage and ingestion (T06, T07, T08)

How the simulator's two streams get validated, deduplicated, normalized and stored, and where the
next components (stream processor T09, offline ETL T10, router/agent T16-T19, simulator feedback T20,
dashboard T22) read and write.

```
simulator JSONL ──(python -m ingestion publish)──► Redpanda: transactions.raw, user.context.events
                                                              │
                                            python -m ingestion run   (or: load <jsonl> without Kafka)
                                                              │
               ┌──────────── parse JSON ─► validate + normalize ─► deduplicate ───────────┐
               │ invalid                                                    duplicate:    │ new
               ▼                                                            dropped       ▼
   PostgreSQL dead_letter_events                    1. PostgreSQL transactions / context_events
                                                    2. Parquet lake  data/lake/<stream>/event_date=…/
                                                    3. Redpanda transactions.validated,
                                                       user.context.events.validated  (for T09)
```

## Running it

```bash
docker compose up -d --wait          # PostgreSQL + Redpanda, creates the 4 topics
python -m infra.migrate              # creates/updates the tables (ingestion also does this on start)

# Without Kafka: load simulator output straight from the JSONL files
python -m ingestion load out/ --run-id dev

# With Kafka: replay simulator output into the raw topics, then consume them
python -m ingestion publish out/
python -m ingestion run --run-id dev                       # Ctrl+C stops cleanly
python -m ingestion run --run-id dev --stop-when-idle 10   # stops after 10 s without messages
```

Useful flags: `--no-postgres`, `--no-parquet`, `--no-topics` / `--topics` (validated topics are off for
`load` unless `--topics`), `--lake-uri`, `--topic-prefix` (isolated test topics), `--group-id`,
`--checkpoint-seconds` (default 10), `--wall-clock` (`load` only).

`run`, `publish` and `load --topics` first check that the topics they need exist, and stop with
"missing topics" otherwise. Create them with `docker compose up -d redpanda-init` (the broker would
otherwise auto-create them with 1 partition instead of 3). Ctrl+C stops after the current batch;
a second Ctrl+C stops immediately (nothing is committed, so the messages are re-read next time).

## run_id

Every table and every Parquet row carries `run_id`, so several simulation runs (dev runs, the three
benchmark systems on the same seed) can live in one database without their event IDs clashing.
One ingestion process handles one run: start a new process with a new `--run-id` for each run.
Always filter by `run_id` in queries.

## Validation and normalization (`ingestion/schemas.py`)

Schemas follow what the engine emits today (`simulator/transactions.py`, `simulator/context_stream.py`).
Unknown fields are rejected, so a new field needs a schema change first.

| Field | Rule |
| --- | --- |
| `event_id` | `^[A-Za-z0-9_.:-]{1,64}$` |
| `event_time`, `device_first_seen` | ISO 8601 with a time zone (naive = rejected), stored as UTC, millisecond precision |
| `amount` | number, rounded to 2 decimals, then `0 < amount <= 1,000,000` |
| `card_type` | `debit` / `credit` (lowercased) |
| `channel` | `W` `H` `C` `S` `R` (uppercased) |
| `currency` | 3 letters, uppercased |
| countries | ISO-2, uppercased; `billing_country` required, `shipping_country` / `ip_country` optional |
| `merchant_category`, `email_domain` | lowercased |
| context `event_type` | `new_device` `login_anomaly` `vpn_proxy` `session` |
| context flags | `vpn_proxy_source` only when `vpn_proxy`; `device_first_seen` only when `new_device` |
| all strings | trimmed; empty = missing; NUL characters and invalid Unicode (lone surrogates) rejected |
| coded fields, amount strings | ASCII only (`"ß"` is not turned into `"SS"`, `"1_000"` is not an amount) |
| `emitted_at` (optional envelope) | between `event_time - 60 s` and `event_time + 7 days` |

Rejected messages go to `dead_letter_events` with `error_type` (`invalid_json`, `unknown_stream`,
`schema_validation`, `event_id_conflict`), the pydantic error list in `errors` (jsonb), the original text
and where it came from (`kafka:<topic>/<partition>@<offset>` or `file:<path>:<line>`).

```sql
SELECT error_type, errors->0->>'msg' AS first_error, count(*)
FROM dead_letter_events WHERE run_id = 'dev' GROUP BY 1, 2 ORDER BY 3 DESC;
```

## Deduplication (`ingestion/dedup.py`)

Key: stream + `event_id`. Same ID and same content (`payload_hash`) = duplicate, dropped and counted.
Same ID with different content = `event_id_conflict`, sent to the DLQ. The window is 72 h of arrival
time (covers the simulator's very-late context events, up to 48 h) and at most 5 million IDs in memory;
PostgreSQL's primary key is the backstop beyond that. On start, ingestion reloads recent IDs from
PostgreSQL, so a restart does not forget what it has seen.

## ingest_time and arrival time

`ingest_time` is when the system learned about an event, and the offline ETL must join on it, not on
`event_time`, to avoid leakage (Data Sources doc). Because the simulator runs on simulated time:

- From Kafka: `ingest_time` = the message timestamp. `publish` sets it to the simulated arrival time.
- From files (`load`, `publish`): JSONL has no arrival time, so it is estimated as the record's
  `emitted_at` field if present, else the latest `event_time` seen so far in that file (lines are written
  in arrival order). Both stream files are merged in that order, so the streams interleave as they arrived.
- A future live producer inside the engine should set the Kafka timestamp to the simulated emit time.

## PostgreSQL tables (`db/migrations/001_core_schema.sql`)

| Table | Holds | Written by |
| --- | --- | --- |
| `transactions` | processed transactions (validated, deduplicated, normalized) | ingestion |
| `context_events` | processed context events | ingestion |
| `decisions` | every ALLOW / ALERT_USER / CANCEL, who decided (`router`, `agent`, `fallback_policy`, `rules_baseline`, `ml_baseline`, `alert_timeout`, `user_reply`), score, route, latency | T16, T18, T24 |
| `labels` | delayed labels: `user_confirmed` → legit, `user_reported_fraud` / `confirmed_fraud` → fraud, `alert_timeout` → uncertain; `label_time` = when it became known | T20 |
| `support_tickets` | support queue: wrongly cancelled legitimate payments, opened/resolved time, penalty cost | T20 |
| `support_queue_log` (view) | one row per ticket open/resolve with the running queue length | T22, T28 |
| `dead_letter_events` | the DLQ | ingestion |
| `schema_migrations` | applied migration files and checksums | `infra/migrate.py` |

Decisions, labels and tickets reference `transactions (run_id, event_id)`, so the transaction must be
ingested first (ingestion writes PostgreSQL before it publishes to the validated topics).

Schema changes: add `db/migrations/002_<name>.sql` and run `python -m infra.migrate`. Never edit a
migration that was already applied; the runner refuses changed checksums.

```sql
-- support-queue peak for a run
SELECT max(queue_length) FROM support_queue_log WHERE run_id = 'dev';
-- labels known at a point in time (point-in-time join)
SELECT t.*, l.label FROM transactions t
LEFT JOIN labels l ON l.run_id = t.run_id AND l.event_id = t.event_id AND l.label_time <= '2026-12-15T00:00:00Z'
WHERE t.run_id = 'dev';
```

## Parquet lake (`ingestion/sinks/parquet.py`, T08)

`data/lake/<stream>/event_date=YYYY-MM-DD/part-*.parquet` with typed columns: `run_id`, the normalized
fields, `payload_hash`; times are `timestamp[ms, UTC]`. Rows are buffered and written at each checkpoint
(or every 50,000 rows), append-only. Read a replay-ordered table with:

```python
from ingestion.sinks.parquet import read_events
txns = read_events("transactions.raw", run_id="dev", start_date="2026-12-14")  # sorted by ingest_time
df = txns.to_pandas()
```

`read_events` drops an event written twice after a crash (keeps the earliest `ingest_time`).

## Validated topics (input for T09)

`transactions.validated` and `user.context.events.validated`, key = `card_id` (per-card order is kept),
value = JSON: `stream`, `run_id`, `payload_hash` and the normalized fields, times as
`2026-12-14T18:42:07.312Z`. Kafka timestamp = `ingest_time`. Delivery is at-least-once: dedup by
`event_id` on the consumer side.

## Guarantees and limits

- At-least-once: Kafka offsets are committed only after every sink has flushed. After a crash,
  messages since the last checkpoint are re-read; PostgreSQL ignores repeats, the lake reader drops them,
  and validated-topic consumers must dedup.
- A crash loses nothing that was committed, but Parquet rows written between the last flush and the
  crash are written again on restart (and dropped by `read_events`).
- The in-memory dedup window holds about 1.4 h at the 1,000 tx/s design rate (5 M IDs); the 72 h window
  holds only at development rates.
- Loading the same files twice into the same `run_id` is safe for queries (PostgreSQL keeps one row
  per event, `read_events` returns each event once) but writes the Parquet files and the dead-letter rows
  a second time. To redo a run, use a new `--run-id` or delete that run's rows and lake files first.
- If the very first event a process sees has an absurd future arrival time, deduplication degrades for
  that process (later outliers are ignored). `emitted_at` is bounded by validation; Kafka timestamps come
  from `publish` or the engine.
- Ground truth (`ground_truth.jsonl`) is not ingested; it stays a simulator file for evaluation.
