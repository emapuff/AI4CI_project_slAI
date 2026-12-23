# Traffic routing (T16) and routing latency (T15)

The router reads `events.validated`, scores every payment with the current model and sends it one of three ways:

| Risk band | What happens | Row in `decisions` |
|---|---|---|
| low | the payment is allowed | `ALLOW`, `decided_by = router` |
| high | the user is asked to confirm: message on `user.alerts` | `ALERT_USER`, `decided_by = router` |
| medium | the agent decides: message on `agent.requests` | none from the router; the action API stores the agent's decision ([CLOSED_LOOP.md](CLOSED_LOOP.md)) |

The bands come from the model (`models/xgb_vN/meta.json`), not from this code. The features come from
`etl.features.FeatureBuilder`, so a payment gets exactly the score it has in the offline ETL.

## Running it

```bash
docker compose up -d --wait              # also creates user.alerts and agent.requests
python -m routing run                    # until Ctrl+C; or --stop-when-idle 10
python -m routing latency --output out/latency.json    # T15, about a minute, needs no server
```

For a run with a topic prefix (see [INGESTION.md](INGESTION.md)) create the two queue topics with the same prefix,
then use the same prefix and the same database as ingestion:

```bash
docker compose exec redpanda rpk topic create bench_rules.user.alerts bench_rules.agent.requests --partitions 3 -X brokers=redpanda:9092
python -m routing run --topic-prefix bench_rules.
```

Set the database in `.env` (`POSTGRES_DB=bench_rules`), or only for the current shell:
`$env:POSTGRES_DB = "bench_rules"` in PowerShell, `export POSTGRES_DB=bench_rules` in Git Bash.

On Windows, set `POSTGRES_HOST=127.0.0.1` in `.env`: Docker Desktop is about 40 ms slower per batch when
`localhost` is reached over IPv6. (The router already uses IPv4 for Kafka.)

## The queues

Both are JSON, keyed by `card_id`. A message can come twice after a crash: consumers must ignore an `event_id`
they have already handled.

`agent.requests` holds an `agent.schemas.AgentRequest`. The agent reads it with
`AgentRequest(**json.loads(message.value()))`.

`user.alerts`:

| Field | Meaning |
|---|---|
| `event_id`, `card_id`, `user_id` | the payment, the card and who to ask |
| `score_time` | when the payment arrived (simulated time) |
| `score`, `risk_band`, `model_version` | 0-100, `high`, version number of the model |
| `reason` | one sentence with the score and the thresholds |
| `payment` | the payment itself: `agent.schemas.PAYMENT_FIELDS` |

## What it guarantees

For each batch the router stores the decisions in PostgreSQL, then fills the queues, then commits the Kafka offsets.
After a crash at any point the batch is routed again:

- no payment is lost;
- there is at most one router decision per payment (unique index, migration 003): the first one stays;
- the routes are the same as without the crash. The card history is only in memory, so every start reads the topic
  from the beginning: records from before the committed offset rebuild the history, the rest are routed.

Repeated `event_id`s in the topic are ignored.

## Limits

- **One router per topic prefix.** A second one by mistake loses nothing, but puts every message on the queues twice.
- **The topic must still have its first record.** Redpanda deletes records after 7 days by default. The router then
  refuses to start, because the features would be wrong. For a longer run:
  `docker compose exec redpanda rpk topic alter-config events.validated --set retention.ms=-1 -X brokers=redpanda:9092`.
- Do not change the number of partitions during a run: it moves cards to another partition and breaks their order.
- Starting takes longer as the topic grows (about 10,000 records per second), and every `event_id` stays in memory.
- After a crash, start again with the same model. Up to 500 records are routed again, and another model could send
  a payment to a queue that does not match its stored decision.
- `decided_at` is wall-clock time. `latency_ms` runs from the moment the router received the record to its decision,
  rounded up; the time a record waited in Kafka before that is not in it.
- If the broker disappears while the router waits for records, `--stop-when-idle` ends normally (exit code 0). Nothing
  is lost, and the next start continues.

### Wrong database

Runs with the same seed have the same `event_id`s, so a router with the wrong `POSTGRES_DB` could find every payment
and every decision already there. It therefore refuses to start on a database that

- `python -m ingestion run` filled from another topic prefix, or
- holds router decisions for another topic prefix (column `decisions.topic_prefix`, migration 003).

A payment that is not in the database at all also stops it. Not detected: another run with the same seed whose
database was filled by `python -m ingestion load`, with or without `--topics` (it does not record the prefix), and has
no router decisions yet. The decisions then go to that database, and its own router refuses to start later. Two runs that share one topic
prefix cannot be told apart either.

## Latency (T15)

`python -m routing latency` on `out_week3_24h` (29,145 payments, 4,577 context events), model v2. Machine: Intel Core
i7-14700HX (28 threads), 32 GB, Windows 11, Python 3.12, XGBoost 3.4.1, other Docker containers running.
Times in ms per payment, lowest and highest of three runs:

| Measurement | p50 | p95 | p99 | max |
|---|---|---|---|---|
| One at a time: features | 0.3-0.4 | 0.5 | 0.7-0.8 | 2-3 |
| One at a time: scoring | 1.4 | 1.9-2.0 | 2.5-2.6 | 36-44 |
| One at a time: total | 1.7-1.8 | 2.4-2.5 | 3.0-3.2 | 37-44 |
| Load, 1,000 payments/s (average) for 20 s | 2.7-2.8 | 5.3-5.4 | 8.0-8.8 | 52-71 |
| Load, 3,000 payments/s (peak) for 10 s | 5.5 | **9.5-9.7** | 50-57 | 115-127 |

The peak test is shorter because the run has only 29,145 payments. The first payment after a start takes 6 to 7 ms.

**Verdict: p95 below 10 ms, within the 100 ms target** (limit 300 ms). The router kept up at both rates: when the last
record arrived, at most 33 were still undecided (the test allows one poll, 500). At 10,000/s (tenfold load, Black Friday)
it did not: that would need several routers, each with its own cards, which this version does not support.

Under load the payments arrive at random on a fixed schedule that does not wait for the router, and the latency
runs from the scheduled arrival to the decision, so waiting behind a slow batch counts.

**These numbers are the router alone.** They leave out the network, Kafka and PostgreSQL. As a check, the whole
service was run three times against the local Docker containers, with records published at the same rates (by a
script that is not in the repo). From publishing a record to its decision, without the first 2 seconds after the
start, when payments waited up to 0.9 s:

| Whole service | p95 in three runs | |
|---|---|---|
| 1,000 payments/s | 36, 100, 100 ms | within the 100 ms target |
| 3,000 payments/s | 145, 295, 374 ms | at the 300 ms limit, no room left |

These runs used `POSTGRES_HOST=127.0.0.1`. With the default `localhost` the service fell behind at 3,000/s (p95 2.4 s and
growing), because of the slow IPv6 connection described above.

At the peak rate the batches grow to about 400 records and take about 100 ms each: a bit more than half in the router,
most of the rest storing the decisions. `python -m routing run` logs the p95 of `latency_ms` when it stops; that is
the router's part only (14-15 ms at 1,000/s, 85-97 ms at 3,000/s in the three runs).
