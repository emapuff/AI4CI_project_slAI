# Storage and ingestion (T01, T06, T07, T08)

How the simulator's output gets validated, deduplicated and stored. Field rules, tables and
dead-letter reason codes are those of [WEEK2_CONTRACTS.md](WEEK2_CONTRACTS.md) (sections 2, 3 and 6);
this file covers how to run it and what it does around them.

```
transactions.raw, user.context.events            labels*.jsonl
   (Redpanda topics or JSONL files)                    |
                  |                                    |
                  +-----> validate, normalize, deduplicate -----> dead_letter_events
                                        |
              +-------------------------+--------------------------+
              v                         v                          v
   PostgreSQL                 Parquet lake                Redpanda (live streams only)
   transactions_raw           data/lake/transactions/     events.validated
   user_context_events        data/lake/context_events/   (both live streams)
   labels                     data/lake/labels/
```

## Setup

Needs Docker Desktop and **Python 3.12 or newer** (`requirements.txt` pins numpy 2.5, which dropped 3.11).

```bash
docker compose up -d --wait        # PostgreSQL + Redpanda, creates the raw and validated topics
pip install -r requirements.txt
python -m infra.migrate            # creates the tables (ingestion also does this on start)
python -m infra.check              # checks PostgreSQL, the broker and the Parquet folder
```

Settings come from `.env` (copy `.env.example`); the defaults work as they are.

## Running it

```bash
# From files: both streams and the labels in one go
python -m simulator.labels --input out
python -m ingestion load out

# Through Redpanda: the two live streams, then the labels from their file
python -m ingestion publish out
python -m ingestion run --stop-when-idle 10      # without the flag: runs until Ctrl+C
python -m ingestion load out/labels.fraud_report.jsonl

# The ETL reads the lake directly
python -m etl.pipeline --input data/lake --as-of 2027-02-15T00:00:00Z --output out/training.csv
```

Useful flags: `--no-postgres` (not supported by Kafka `run`), `--no-parquet`, `--no-topics` / `--topics`
(validated topics are off for `load` unless `--topics`), `--lake-uri`, `--topic-prefix`, `--group-id`,
`--checkpoint-seconds` (default 10), `--max-reorder-buffer` (default 10,000), and
`--sequence-gap-timeout` (default 30 seconds).

`run --poll-seconds` is how long one poll waits to fill its batch: use 0.01 for a live run, where each record
must pass at once, and keep the default (1.0) for bulk, where 0.01 can overflow the reorder buffer before every
partition is read.

**One database and one lake per simulation run.** `event_id` and `ingest_seq` start over in every run, so
records of a second run are rejected (`ingest_seq ... already belongs to ...`). For the benchmark runs:

```bash
docker compose exec postgres createdb -U slai bench_rules
```

then set `POSTGRES_DB=bench_rules` and `LAKE_URI=data/lake_bench_rules` (in `.env` or the environment)
before loading that run.

The Kafka path also needs a unique topic prefix per simulation run; the checkpoint table in that run's
database uses the prefix as its durable sequence scope. Create the prefixed topics before publishing:

```bash
RUN=bench_rules.
for topic in transactions.raw user.context.events events.validated; do
  docker compose exec redpanda rpk topic create "${RUN}${topic}" --partitions 3 -X brokers=redpanda:9092
done
python -m ingestion publish out --topic-prefix "$RUN"
python -m ingestion run --topic-prefix "$RUN" --stop-when-idle 10
# To continue this same run after a stop or restart, add --resume:
python -m ingestion run --topic-prefix "$RUN" --resume --stop-when-idle 10
```

Never reuse a topic prefix for a new simulation run: `ingest_seq` restarts at 1. A previously checkpointed
prefix is refused unless `--resume` is supplied for the same simulation run. Run creates a PostgreSQL
checkpoint and holds a session-level advisory lock for the prefix, so only one merger can own it at a time.
The merger releases only contiguous sequences, buffering at most 10,000 records by default. A missing
sequence that remains absent for 30 seconds, a full buffer, or an unsequenced raw record stops ingestion;
it does not skip the gap. A missing sequence can recover if that record arrives before the timeout.
Unsequenced records go to the dead-letter sink and halt the source. Since Kafka records are immutable,
repair requires rebuilding/replaying corrected input rather than editing the record in place; offsets
remain uncommitted while the source is blocked.
This global sequence gate is intentionally one logical merger per prefix; scale consumers downstream of
`events.validated`. Scaling the merger itself requires a partitionable ordering contract, such as per-card
sequences, rather than only the current global sequence.

## What ingestion does to a record

- `ingest_time` and `ingest_seq` are kept exactly as the simulator stamped them.
- Strings are trimmed, codes get their usual case (`EUR`, `debit`), times become UTC with milliseconds,
  amounts are rounded to 2 decimals. Missing optional fields stay null.
- Fields that are not in the contract are ignored, with one warning per field in the log.
- Same id and same content: a duplicate, dropped and counted. Same id, different content: the first
  arrival stays, the other goes to the dead-letter queue.
- A label needs its transaction to be stored already; otherwise it goes to the dead-letter queue.

Rejected records and why:

```sql
SELECT stream, reason_code, error, count(*) FROM dead_letter_events GROUP BY 1, 2, 3 ORDER BY 4 DESC;
```

Records that are not valid JSON get `bad_type`; an unknown stream gets `bad_value`.

## Tables

| Table | Holds | Written by |
| --- | --- | --- |
| `transactions_raw`, `user_context_events` | as in WEEK2_CONTRACTS.md section 6 | ingestion |
| `labels` | delayed fraud reports and alert replies/timeouts | ingestion, T20 |
| `dead_letter_events` | rejected records (`received_at` is wall-clock time) | ingestion |
| `ingestion_order_checkpoints` | last sink-flushed `ingest_seq` per topic prefix | Kafka ingestion |
| `decisions` | every ALLOW / ALERT_USER / CANCEL: who decided, route, score, latency | T16, T18, T20, T24 |
| `support_tickets` | legitimate payments that were wrongly cancelled, with a penalty cost; T20 also writes `support_tickets.jsonl` | T20 |
| `support_queue_log` (view) | one row per ticket opened or resolved, with the queue length | T22, T28 |

`tests/test_db_schema.py` builds the tables from the SQL in WEEK2_CONTRACTS.md and fails if ours differ.
To change the schema, add `db/migrations/002_<name>.sql` (and update the contract); the runner refuses a
migration that changed after it was applied.

## Combined validated topic (input for T09)

Both live streams are published to `events.validated`, keyed by `card_id`. The payload includes the
original `stream` (`transactions.raw` or `user.context.events`) and normalized record fields, so the
processor can pass it directly to `etl.features.FeatureBuilder.process`.

The file loader merges the streams by their shared `ingest_seq`. The Kafka source holds records across
polls and releases only a contiguous `ingest_seq` sequence before validation. It persists the last
sink-flushed sequence in PostgreSQL before committing offsets, and does not commit offsets while a gap
or unsequenced record is pending. The validated sink sorts accepted events before publishing and
rejects a sequence regression across writes rather than silently publishing out of order. Kafka
ordering is per partition; keying by `card_id` keeps both streams for a card in the same partition.
Event-time-late records keep their original `event_time` and are processed when they arrive.

The former `transactions.validated` and `user.context.events.validated` topics are no longer written.
Consumers should subscribe to `events.validated`.

## Guarantees and limits

- At-least-once: Kafka offsets are committed only after every sink has flushed. After a crash the last
  few seconds are processed again. PostgreSQL ignores the repeats, and the ETL and `read_events` drop
  them; consumers of `events.validated` must drop repeated `event_id`s themselves.
- Loading the same files twice is safe for queries, but writes the Parquet files and the dead letters again.
- The in-memory duplicate check covers 72 h of arrival time and at most 5 million records; PostgreSQL's
  unique keys are the backstop after that.
- `ground_truth.jsonl` is not ingested; it stays a simulator file for evaluation.
