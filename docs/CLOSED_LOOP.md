# The closed loop: MCP server (T17), action API (T19) and worker (part of T21)

The simulator runs live. After each simulated second it waits until every payment of that second has a
decision, then gives the decisions to its engine and goes on. A CANCEL therefore changes what happens next.

```
            closed_loop simulate (one process)
  +------------------------------------------------+
  | engine.step() -> new records                   |--> transactions.raw, user.context.events
  |   ^                |                           |        |
  |   |                v                           |        v
  |   |          who is undecided?                 |    ingestion --> PostgreSQL, events.validated
  |   |            ^               ^               |                           |
  |  apply in      | ALLOW rows    | POST          |                           v
  |  arrival       | of the router | /actions/...  |                        router --> decisions (low, high)
  |  order         | (decisions)   |  API :8800    |                         |  |
  +----------------|---------------|---------------+          agent.requests |  | user.alerts
                   |               |                                         v  v
              PostgreSQL           +---------------------------------- closed_loop work (agent)
                   ^                                                         |
                   +------------------- mcp_server :8801 <-------------------+  tools over MCP
```

| Part | What it does |
|---|---|
| `closed_loop simulate` | Runs the simulator and action API; writes the streams, ground truth, alert outcomes, alert labels, and support tickets at the end. |
| `ingestion run` | As before (see [INGESTION.md](INGESTION.md)). |
| `routing run` | As before (see [ROUTING.md](ROUTING.md)). Low risk is allowed, high risk asks the user, medium goes to the agent. |
| `mcp_server` | The agent's three read-only tools over PostgreSQL: `score_transaction`, `get_user_history`, `get_location_context`. They only see what had arrived before the payment. |
| `closed_loop work` | Gives medium payments to the agent and sends its decisions to the API. Also takes the router's alerts to the API. |

## Running it

Needs Docker Desktop and Python 3.12 or newer (`pip install -r requirements.txt`). Open a **new** PowerShell
window in the repository folder, with the virtual environment active:

```powershell
$run = "demo1"          # a new name for every run: lower-case letters and digits
docker compose up -d --wait
docker compose exec postgres createdb -U slai $run
foreach ($t in "transactions.raw", "user.context.events", "events.validated", "user.alerts", "agent.requests") {
  docker compose exec redpanda rpk topic create "$run.$t" --partitions 3 -X brokers=redpanda:9092 }

$env:POSTGRES_DB = $run; $env:POSTGRES_HOST = "127.0.0.1"; $env:LAKE_URI = "out_$run/lake"   # after docker compose, which reads them too
foreach ($c in "ingestion run --topic-prefix $run. --group-id $run.ingestion --poll-seconds 0.01",
               "routing run --topic-prefix $run. --group-id $run.router",
               "mcp_server --topic-prefix $run.", "closed_loop work --topic-prefix $run.") {
  Start-Process powershell -ArgumentList "-NoExit", "-Command", "python -m $c" }
python -m closed_loop simulate --topic-prefix "$run." --output "out_$run" --minutes 30
```

The last command runs the simulation and ends by itself. `--minutes` is simulated time. It prints how many
payments there were, how long it waited for decisions and who decided what. The output files are in `out_demo1`.

- The worker asks the LLM of `config/simulator.yaml` with `LLMHUB_API_KEY` from your `.env`. To run without
  an LLM, put `--no-llm` after `closed_loop work`: the cost rule then decides.
- Do not add `--stop-when-idle` to ingestion or the router: a slow LLM looks like idling.
- Close the four new windows when the simulator has finished, and **before you start another run**. An old
  MCP server keeps port 8801, so the new one cannot start. The new worker does not accept the old one (its
  address contains the run name) and stops after 60 s with an error.

Measured on one laptop with `--minutes 30 --no-llm` (10,000 cardholders, 887 payments): about 2 to 2.5 minutes, of which
33-64 s waiting for decisions (0.05-0.1 s for each second with a payment). The output files were the same as
those of an offline run.

Without `--minutes` it simulates a whole day. Expect well over an hour, plus the time of the LLM for about
170 medium payments, one after the other.

## The action API

It runs inside the simulator, on `http://127.0.0.1:8800`, only while the simulator runs.
`http://127.0.0.1:8800/docs` is a page to try it.

`POST /actions/{action}`, where `action` is `ALLOW`, `ALERT_USER` or `CANCEL`:

| Field | |
|---|---|
| `event_id`, `topic_prefix`, `decided_by`, `reason` | required |
| `at` | the simulated time when an answer takes effect, for example `2026-12-14T00:20:00Z`. Required for `user_reply` and `alert_timeout`, not allowed for the others |
| `route`, `risk_score`, `model_version`, `latency_ms` | optional |

| `decided_by` | May send |
|---|---|
| `router` | `ALERT_USER` (its ALLOWs are read from the table) |
| `agent`, `fallback_policy` | `ALLOW`, `ALERT_USER` |
| `user_reply`, `alert_timeout` | `ALLOW`, `CANCEL` |

A payment has one decision and, if that was `ALERT_USER`, one answer. The first one stays.

| Status | When |
|---|---|
| 200 | `accepted`, or `repeated`: the same action was already there |
| 400 | the `topic_prefix` of another run |
| 404 | this run has no such payment |
| 409 | another decision or answer exists, there is no open alert, or the simulator is already at `at` |
| 422 | unknown action, invalid body, or an action this sender may not send |
| 500 | PostgreSQL failed; send it again |

### Example: the user says "that was not me"

This only shows how to make the call. An attack lasts seconds of simulated time, so only an answer within
seconds of the payment stops one; this one, 4 minutes later, is too late for that. (The 30-minute run above
has no fraud at all.) The simulated users (T20) answer most alerts first, and then the call gets a 409: set
`user_feedback.no_response_probability` to 1.0 in `config/simulator.yaml` to answer by hand.

While the simulator runs and has made an alert, in another PowerShell window in the repository folder. It takes the newest alert and
answers 4 simulated minutes after the payment, before the alert expires:

```powershell
$run = "demo1"
$a = docker compose exec -T postgres psql -U slai -d $run -Atc "SELECT json_build_object('event_id', d.event_id, 'at', t.ingest_time + interval '4 minutes') FROM decisions d JOIN transactions_raw t USING (event_id) WHERE d.action = 'ALERT_USER' ORDER BY d.decision_id DESC LIMIT 1" | ConvertFrom-Json
$body = @{event_id = $a.event_id; topic_prefix = "$run."; decided_by = "user_reply"; reason = "not me"; at = $a.at} | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8800/actions/CANCEL -ContentType application/json -Body $body
```

A 409 that says `too late` means the simulator has passed that time: run the lines again, or with more minutes.

## When something stops

| What | What happens |
|---|---|
| Ingestion dies | Start it again with `--resume`. After a hard kill Kafka waits up to 45 s first. |
| Router dies | Start it again. |
| Worker dies | Start it again. The message comes again; the API keeps the first decision. |
| MCP server dies | Start it again within 60 s and the worker goes on. Later than that, restart the worker too. |
| Simulator dies or Ctrl+C | The run is lost, because its state is only in memory. Start a new run. No output files are written. |
| A part stays away for 900 s | The simulator stops with exit code 1 and says where the payments are stuck. |
| PostgreSQL goes away | The simulator stops at once. The run is lost. |
| Redpanda goes away | The simulator stops when a delivery fails (about a minute), at the latest after 900 s. The run is lost. |

A laptop that sleeps for more than 15 minutes while the simulator is waiting ends the run.

To start a part again, open a new window, set `$run` and then the three `$env:` variables as above, and run its command.

## Deleting a finished run

In a new window, a minute after the four windows are closed (Kafka needs that long to see it):

```powershell
$run = "demo1"
docker compose exec redpanda rpk group delete "$run.ingestion" "$run.router" "$run.worker" -X brokers=redpanda:9092
foreach ($t in "transactions.raw", "user.context.events", "events.validated", "user.alerts", "agent.requests") {
  docker compose exec redpanda rpk topic delete "$run.$t" -X brokers=redpanda:9092 }
docker compose exec postgres dropdb -U slai $run
Remove-Item -Recurse "out_$run"
```

## T20: simulated user feedback

After `ALERT_USER`, the in-process user simulator has a 90% response chance and a 10% no-response chance by
default. These are configurable assumptions, not rates estimated from CIS/e-commerce data: those datasets
do not contain alert delivery or reply events. The 10% default reuses the existing missed-alert assumption.
Replies are scheduled 2–30 simulated seconds after the alert from a dedicated seeded random stream.

For this first version, the simulated user confirms a legitimate payment (`ALLOW`) and denies a fraudulent
payment (`CANCEL`). `ALLOW` resolves the alert as `confirmed`; `CANCEL` resolves it as `cancelled` and stops
only that active attack.

An unanswered alert expires at the configured timeout (300 seconds by default). Its payment is then cancelled:
`decisions` gets a `CANCEL` by `alert_timeout`. The alert and its label stay `uncertain`, because a timeout is not
proof of fraud. An answer for a later moment changes nothing.

Replies are applied in memory and also stored in PostgreSQL's existing `decisions` and `labels`
tables; no schema migration is needed. Every alert is written to `alert_outcomes.jsonl` and the ETL-compatible
`labels.alerts.jsonl`. A wrongly cancelled legitimate payment is inserted into `support_tickets` and written
to `support_tickets.jsonl`, with the reason `alert_timeout` or `legit_payment_cancelled` (a reply). The simulated
users never reject their own payment, so all tickets of a normal run come from timeouts.

## Limits

- The LLM decides how long a run takes: the simulator waits for every medium payment.
- An unreachable LLM does not stop a run: the cost rule decides, stored as `fallback_policy`. An LLM may also
  answer differently the next time. With `--no-llm` a run is fully repeatable.
- No login: any program on this computer can send decisions. The API and the MCP server listen on 127.0.0.1 only.
- One simulator, router and ingestion per run. Two runs at the same time need different ports
  (`--port` for the simulator and the MCP server, `--api-url` and `--mcp-url` for the worker).
- An MCP server on the database of another run with the same seed is not noticed.
- Keep the same model during a run. The worker stops if the router scored a payment with another version, but an MCP
  server restarted with another model is not noticed.
- Tool calls are only logged, not stored.

## Tests

`python -m pytest tests/test_closed_loop_end_to_end.py` runs all five commands on a throwaway database and
topics, with a fake LLM (about 3 minutes). `tests/test_closed_loop.py`, `tests/test_worker.py` and
`tests/test_mcp_server.py` test the parts.
