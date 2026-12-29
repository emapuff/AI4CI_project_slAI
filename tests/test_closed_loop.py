"""T19: the live simulator and the action API.

Most tests run without any server: a fake producer hands the published payments to a thread that decides
them through the real HTTP API, and a fake connection plays the router's rows. The tests of the stored
rows need PostgreSQL (and one of them Redpanda) and are skipped when the server is not running.
"""

from __future__ import annotations

import json
import queue
import random
import socket
import threading
import time
import urllib.error
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from confluent_kafka import Producer

from closed_loop.api import create_app, serve
from closed_loop.decisions import DecisionBody, DecisionBook, DecisionConflict
from closed_loop.simulate import LiveSimulation, LoopError, require_new_run
from closed_loop.user_feedback import UserFeedbackSimulator
from infra.postgres import connect
from infra.settings import REPO_ROOT
from ingestion.contracts import STREAMS, iso_ms
from ingestion.sinks.kafka import Interrupted
from simulator.clock import SimulatedClock, parse_utc_iso
from simulator.context_stream import generate as context_generate
from simulator.engine import SimulationEngine
from simulator.profiles import load_yaml
from simulator.scenarios import build_handlers
from tests.live_servers import temp_database, temp_topics

PREFIX = "t."
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def post(url, action, host=None, raw=None, **body):
    """(status, JSON body or text)."""
    data = raw if raw is not None else json.dumps(body).encode()
    headers = {"Content-Type": "application/json", **({"Host": host} if host else {})}
    request = urllib.request.Request(f"{url}/actions/{action}", data, headers)
    try:
        with _OPENER.open(request, timeout=20) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as exc:
        text = exc.read().decode()
        try:
            return exc.code, json.loads(text)
        except ValueError:
            return exc.code, text


def decision(event_id, sender="agent", **extra):
    return {"event_id": event_id, "topic_prefix": PREFIX, "decided_by": sender, "reason": "because", **extra}


# -- fakes ----------------------------------------------------------------------


class FakeConnection:
    """Answers the queries of DecisionBook, like a database that the router writes to."""

    def __init__(self):
        self.stored = set()  # payments ingestion has stored
        self.router = {}  # event_id -> action of the router's row
        self.rows = []
        self.labels = []
        self.support_tickets = []
        self.rejected = []

    def execute(self, query, params=None):
        if query.startswith("SELECT event_id FROM decisions"):
            rows = [(e,) for e in params[0] if self.router.get(e) == "ALLOW"]
        elif query.startswith("INSERT INTO decisions"):
            self.rows.append(params)
            rows = []
        elif query.startswith("INSERT INTO labels"):
            self.labels.append(params)
            rows = []
        elif query.startswith("INSERT INTO support_tickets"):
            self.support_tickets.append(params)
            rows = []
        elif "FROM transactions_raw t" in query:
            rows = [(e, self.router.get(e)) for e in params[0] if e in self.stored]
        elif "dead_letter_events" in query:
            rows = self.rejected[:1]
        else:
            raise AssertionError(query)
        return SimpleNamespace(fetchall=lambda: rows, fetchone=lambda: rows[0] if rows else None)


class FakeProducer:
    def __init__(self, on_payments=lambda payments: None, error=None, remaining=0):
        self.sent = []  # (topic, key, value)
        self.flushes = 0
        self.flushed_at = None
        self._on_payments = on_payments
        self._error = error
        self._remaining = remaining
        self._pending = []
        self._callbacks = []

    def produce(self, topic, key, value, on_delivery):
        self.sent.append((topic, key, value))
        self._callbacks.append(on_delivery)
        if topic.endswith("transactions.raw"):
            self._pending.append(json.loads(value))

    def poll(self, timeout):
        return 0

    def flush(self, timeout):
        self.flushes += 1
        self.flushed_at = self.flushed_at or time.monotonic()
        if self._error:
            for callback in self._callbacks:
                callback(self._error, None)
        payments, self._pending = self._pending, []
        if payments:
            self._on_payments(payments)
        return self._remaining


class Decider:
    """Router and worker in one thread: random order and delays, but what it decides depends on the id only."""

    def __init__(self, url, connection, seed, policy):
        self.url, self.connection, self.policy = url, connection, policy
        self.random = random.Random(seed)
        self.decided = set()
        self.errors = []
        self.batches = queue.Queue()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while (batch := self.batches.get()) is not None:
            try:
                self.random.shuffle(batch)
                for payment in batch:
                    time.sleep(self.random.random() * 0.004)
                    self._decide(payment["event_id"])
            except Exception as exc:  # shown by the test
                self.errors.append(exc)

    def _decide(self, event_id):
        kind = self.policy(event_id)
        self.decided.add(event_id)  # before it can count
        if kind == "low":
            self.connection.router[event_id] = "ALLOW"
            return
        if kind == "high":
            self.connection.router[event_id] = "ALERT_USER"
            action, sender = "ALERT_USER", "router"
        else:
            action, sender = kind, "agent"
        for _ in range(1 + (self.random.random() < 0.2)):  # sometimes delivered twice
            status, body = post(self.url, action, **decision(event_id, sender))
            assert status == 200, body

    def close(self):
        self.batches.put(None)
        self.thread.join(30)
        assert not self.errors, self.errors


def mixed(event_id):
    return ("low", "low", "high", "ALLOW", "ALERT_USER")[zlib.crc32(event_id.encode()) % 5]


def make_engine(out, minutes=2.0, fraud_rate=0.1, late_fraction=0.02):
    config = load_yaml(REPO_ROOT / "config" / "simulator.yaml")
    calibration = config["engine"]["calibration"]
    config["engine"].update(
        start_time="2026-12-14T18:00:00Z", duration_hours=minutes / 60, n_cardholders=200,
        calibration={name: str(REPO_ROOT / path) for name, path in calibration.items()},
    )
    config["transactions"].update(rate_multiplier=200.0, late_fraction=late_fraction)
    config["fraud_scenarios"]["fraud_rate"] = fraud_rate
    return SimulationEngine.from_config(
        config, scenarios=build_handlers(config["fraud_scenarios"]), context_generator=context_generate,
        output_dir=out,
    )


def read(paths):
    return {name: path.read_bytes() for name, path in paths.items()}


def payment_lines(files):
    return [json.loads(line) for line in files["transactions"].decode().splitlines()]


def live(out, seed, policy=mixed, on_apply=None, user_feedback=None, connection=None, **engine_args):
    """A whole live run; returns (files, apply_decision calls, producer, simulation)."""
    engine = make_engine(out, **engine_args)
    connection = connection or FakeConnection()
    book = DecisionBook(connection, PREFIX)
    calls = []
    with serve(create_app(book), 0) as port:
        url = f"http://127.0.0.1:{port}"
        decider = Decider(url, connection, seed, policy)
        producer = FakeProducer(decider.batches.put)
        apply = engine.apply_decision

        def spy(event_id, action, responder=None, now=None):
            published = {json.loads(v)["event_id"] for t, _, v in producer.sent if t.endswith("transactions.raw")}
            assert published <= decider.decided, "the engine got a decision before the step was decided"
            calls.append((event_id, action, responder, now))
            apply(event_id, action, responder=responder, now=now)
            if on_apply:
                on_apply(url, engine, event_id, action, now)

        engine.apply_decision = spy
        simulation = LiveSimulation(
            engine, book, producer, topic_prefix=PREFIX, stall_seconds=20, user_feedback=user_feedback
        )
        files = read(simulation.run())
        decider.close()
    return files, calls, producer, simulation


@pytest.fixture(scope="module")
def offline(tmp_path_factory):
    return read(make_engine(tmp_path_factory.mktemp("offline"), late_fraction=0.5).run())


# -- the loop ---------------------------------------------------------------------


def test_timing_changes_nothing_and_every_step_is_waited_for(tmp_path, offline):
    first, first_calls, producer, simulation = live(tmp_path / "a", 1, late_fraction=0.5)
    second, second_calls, _, _ = live(tmp_path / "b", 2, late_fraction=0.5)
    assert first_calls == second_calls
    core = lambda files: {key: files[key] for key in ("transactions", "context", "ground_truth")}
    assert core(first) == core(second) == core(offline)
    assert first["alert_outcomes"] == second["alert_outcomes"]

    payments = payment_lines(first)
    assert max(sum(p["ingest_time"] == q["ingest_time"] for q in payments) for p in payments) > 1
    end = "2026-12-14T18:02:00.000Z"
    assert any(p["ingest_time"] >= end for p in payments), "no payment was held back past the end"
    # once per payment, in ingest_seq order, at the payment's own time
    assert [(c[0], c[3]) for c in first_calls] == [(p["event_id"], parse_utc_iso(p["ingest_time"])) for p in payments]
    assert {c[1] for c in first_calls} == {"ALLOW", "ALERT_USER"}
    assert f"{len(payments)} payments" in simulation.summary() and "router/ALLOW=" in simulation.summary()

    # published in arrival order, with the bytes and keys of `ingestion publish`
    values = [json.loads(v) for _, _, v in producer.sent]
    assert [v["ingest_seq"] for v in values] == list(range(1, len(values) + 1))
    assert [v.encode() for t, _, v in producer.sent if t == PREFIX + "transactions.raw"] == first["transactions"].splitlines()
    assert all(key == json.loads(v)["card_id"] for _, key, v in producer.sent)


def test_cancels_stop_the_attacks(tmp_path):
    def run(out, seed):
        sent = []

        def cancel(url, engine, event_id, action, now):
            truth = engine._truth_by_event_id.get(event_id)
            if action != "ALERT_USER":
                return
            if truth is not None and truth.is_fraud:
                reply, at = "CANCEL", iso_ms(now + timedelta(seconds=3.5))  # between two steps
            elif not sent:
                reply, at = "ALLOW", "2030-01-01T00:00:00Z"  # after the end of the run
            else:
                return
            status, body = post(url, reply, **decision(event_id, "user_reply", at=at))
            assert status == 200, body
            sent.append((event_id, reply, parse_utc_iso(at)))

        files, calls, _, _ = live(out, seed, policy=lambda e: "high", on_apply=cancel, minutes=1.5, fraud_rate=0.2)
        assert sorted(sent) == sorted((c[0], c[1], c[3]) for c in calls if c[2] == "user_reply")  # applied at `at`
        assert {reply for _, reply, _ in sent} == {"CANCEL", "ALLOW"}
        return files, calls

    first, first_calls = run(tmp_path / "a", 1)
    second, second_calls = run(tmp_path / "b", 2)
    core = lambda files: {key: files[key] for key in ("transactions", "context", "ground_truth")}
    assert core(first) == core(second) and first_calls == second_calls
    offline = read(make_engine(tmp_path / "offline", minutes=1.5, fraud_rate=0.2).run())
    assert core(first) != core(offline)

    def frauds(files):
        return sum(json.loads(line)["is_fraud"] for line in files["ground_truth"].decode().splitlines())

    assert frauds(first) < frauds(offline)


def test_simulated_user_replies_are_saved_and_persisted(tmp_path):
    connection = FakeConnection()
    feedback = UserFeedbackSimulator(
        seed=7, no_response_probability=0, response_delay_seconds=(2, 2)
    )
    files, calls, _, _ = live(
        tmp_path / "out",
        1,
        policy=lambda _: "high",
        user_feedback=feedback,
        connection=connection,
        minutes=1.5,
        fraud_rate=0.2,
    )
    alerts = [json.loads(line) for line in files["alert_outcomes"].decode().splitlines()]
    assert {row["outcome"] for row in alerts} >= {"confirmed", "cancelled"}
    assert all(
        row["outcome"] == ("cancelled" if row["is_fraud"] else "confirmed")
        for row in alerts
    )
    labels = [json.loads(line) for line in files["alert_labels"].decode().splitlines()]
    assert {row["label_source"] for row in labels} == {"alert_reply"}
    assert all(
        row["label"] == ("fraud" if alert["is_fraud"] else "legit")
        for alert, row in zip(alerts, labels)
    )
    assert any(responder == "user_reply" for _, _, responder, _ in calls)
    assert connection.rows and all(row[3] == "user_reply" for row in connection.rows)
    assert len(connection.labels) == len(alerts)
    assert files["support_tickets"].decode() == ""


def test_missed_user_alerts_resolve_uncertain_at_timeout(tmp_path):
    feedback = UserFeedbackSimulator(
        seed=7, no_response_probability=1, response_delay_seconds=(2, 2)
    )
    connection = FakeConnection()
    files, calls, _, simulation = live(
        tmp_path / "out",
        1,
        policy=lambda _: "high",
        user_feedback=feedback,
        connection=connection,
        minutes=0.5,
        fraud_rate=0.2,
    )
    alerts = [json.loads(line) for line in files["alert_outcomes"].decode().splitlines()]
    assert alerts
    assert all(row["outcome"] == "uncertain" for row in alerts)
    assert all(row["resolved_by"] == "alert_timeout" for row in alerts)
    assert not any(responder == "user_reply" for _, _, responder, _ in calls)
    assert all(row[3] == "uncertain" and row[4] == "alert_timeout" for row in connection.labels)
    # every payment is cancelled when its alert expires, and the legitimate ones become tickets
    assert sorted((row[0], iso_ms(row[1]), row[2], row[3]) for row in connection.rows) == sorted(
        (row["event_id"], row["expires_at"], "CANCEL", "alert_timeout") for row in alerts
    )
    legit = sorted(row["event_id"] for row in alerts if not row["is_fraud"])
    assert legit and sorted(row[0] for row in connection.support_tickets) == legit
    assert {row[3] for row in connection.support_tickets} == {"alert_timeout"}
    assert "alert_timeout/CANCEL=" in simulation.summary()


class FakeEngine:
    """Just enough engine: ``steps`` lists (payments, context events) of each second."""

    def __init__(self, out, steps):
        self.clock = SimulatedClock.from_config("2026-12-14T00:00:00Z", duration_hours=len(steps) / 3600)
        self.out, self.steps = out, list(steps)
        self._transactions_sink, self._context_sink = [], []
        self.applied = []
        self.seq = 0

    def step(self):
        for count, sink, kind in zip(self.steps.pop(0), (self._transactions_sink, self._context_sink), "tc"):
            for _ in range(count):
                self.seq += 1
                sink.append({"event_id": f"{kind}{self.seq}", "card_id": "card",
                             "ingest_time": iso_ms(self.clock.now), "ingest_seq": self.seq})
        self.clock.tick()

    def drain_delayed(self):
        return 0

    def apply_decision(self, event_id, action, responder=None, now=None):
        self.applied.append(event_id)

    def write_jsonl_sinks(self):
        self.out.mkdir()
        return {}

    def finalize_alerts(self):
        pass

    def resolved_alerts(self):
        return []

    def support_ticket_for_alert(self, event_id):
        return None


def test_a_step_without_a_payment_does_not_wait(tmp_path):
    engine = FakeEngine(tmp_path / "out", [(0, 2), (0, 1), (0, 0)])
    producer = FakeProducer()
    LiveSimulation(engine, DecisionBook(FakeConnection(), PREFIX), producer, topic_prefix=PREFIX).run()
    assert len(producer.sent) == 3 and producer.flushes == 1  # only the flush at the end


def test_a_decision_can_come_as_soon_as_a_payment_is_produced(tmp_path):
    book = DecisionBook(FakeConnection(), PREFIX)

    class Instant(FakeProducer):
        def produce(self, topic, key, value, on_delivery):
            book.submit("ALLOW", DecisionBody(**decision(json.loads(value)["event_id"])))

    engine = FakeEngine(tmp_path / "out", [(1, 0)])
    LiveSimulation(engine, book, Instant(), topic_prefix=PREFIX).run()
    assert engine.applied == ["t1"]


def test_a_new_decision_restarts_the_stall_timer(tmp_path):
    book = DecisionBook(FakeConnection(), PREFIX)

    def slowly(payments):
        for i, payment in enumerate(payments, 1):
            body = DecisionBody(**decision(payment["event_id"]))
            threading.Timer(0.25 * i, book.submit, ("ALLOW", body)).start()

    engine = FakeEngine(tmp_path / "out", [(5, 0)])
    LiveSimulation(engine, book, FakeProducer(slowly), topic_prefix=PREFIX, stall_seconds=0.7).run()
    assert engine.applied == ["t1", "t2", "t3", "t4", "t5"]


def failing_run(tmp_path, connection=None, on_payments=None, error=None, remaining=0, **options):
    connection = connection or FakeConnection()
    out = tmp_path / "out"
    producer = FakeProducer(on_payments or (lambda payments: None), error, remaining)
    engine = FakeEngine(out, [(1, 1), (1, 0)])
    try:
        LiveSimulation(engine, DecisionBook(connection, PREFIX), producer, topic_prefix=PREFIX,
                       **{key: value(producer) if callable(value) else value for key, value in options.items()}).run()
    finally:
        assert not out.exists() and engine.applied == []


@pytest.mark.parametrize(
    "stored, router, text",
    [
        (False, None, "ingestion has not stored it"),
        (True, None, "waiting for the agent, or the router is not running"),
        (True, "ALERT_USER", "its alert was not delivered: is the worker running"),
    ],
)
def test_no_decision_stops_the_run_and_says_where_it_is(tmp_path, stored, router, text):
    connection = FakeConnection()

    def arrive(payments):
        for payment in payments:
            if stored:
                connection.stored.add(payment["event_id"])
            if router:
                connection.router[payment["event_id"]] = router

    with pytest.raises(LoopError, match=f"t1: .*{text}"):
        failing_run(tmp_path, connection, arrive, stall_seconds=0.3)


def test_a_rejected_payment_stops_the_run_soon(tmp_path):
    connection = FakeConnection()
    connection.rejected = [("bad_value", "amount")]
    started = time.monotonic()
    with pytest.raises(LoopError, match="rejected a payment .bad_value: amount"):
        failing_run(tmp_path, connection)
    assert time.monotonic() - started < 2


def test_a_stop_request_while_waiting(tmp_path):
    def should_stop(producer):
        return lambda: producer.flushed_at is not None and time.monotonic() - producer.flushed_at > 0.3

    with pytest.raises(Interrupted):
        failing_run(tmp_path, should_stop=should_stop)


def test_a_failed_delivery_stops_the_run(tmp_path):
    with pytest.raises(LoopError, match="broker gone"):
        failing_run(tmp_path, error="broker gone")


def test_an_undelivered_message_stops_the_run(tmp_path):
    with pytest.raises(LoopError, match="1 messages waiting"):
        failing_run(tmp_path, remaining=1, stall_seconds=0.5)


def test_a_taken_port_is_an_os_error():
    with socket.create_server(("127.0.0.1", 0)) as taken:
        with pytest.raises(OSError):
            with serve(create_app(DecisionBook(FakeConnection(), PREFIX)), taken.getsockname()[1]):
                pass


# -- the book and the API, without a database -----------------------------------


def payment(event_id, seq, at="2026-12-14T00:00:10.000Z"):
    return {"event_id": event_id, "ingest_seq": seq, "ingest_time": at}


def test_replies_apply_in_time_and_arrival_order_and_not_too_late():
    connection = FakeConnection()
    book = DecisionBook(connection, PREFIX)
    book.expect([payment("a", 1), payment("b", 2), payment("c", 3)])
    for event_id in "abc":
        book.submit("ALERT_USER", DecisionBody(**decision(event_id)))

    def reply(event_id, second):
        at = f"2026-12-14T00:00:{second}Z"
        return book.submit("CANCEL", DecisionBody(**decision(event_id, "user_reply", at=at)))

    with pytest.raises(DecisionConflict, match="must be after"):
        reply("a", 10)
    assert [reply("c", 20), reply("b", 20), reply("a", 30)] == ["accepted"] * 3
    answer_rows = [row for row in connection.rows if row[3] == "user_reply"]
    assert [row[1] for row in answer_rows] == [
        datetime(2026, 12, 14, 0, 0, second, tzinfo=timezone.utc) for second in (20, 20, 30)
    ]
    now = datetime(2026, 12, 14, 0, 0, 20, tzinfo=timezone.utc)  # exactly the time of two of them
    assert [r.event_id for r in book.due_replies(now)] == ["b", "c"]
    assert reply("b", 40) == "repeated"  # still the same answer after it was applied
    book.expect([payment("d", 4)])
    book.submit("ALERT_USER", DecisionBody(**decision("d")))
    with pytest.raises(DecisionConflict, match="already at 2026-12-14T00:00:20.000Z"):
        reply("d", 20)
    assert [r.event_id for r in book.due_replies(now + timedelta(days=1))] == ["a"]


def test_alert_labels_and_false_cancellation_tickets_are_persisted():
    connection = FakeConnection()
    book = DecisionBook(connection, PREFIX)
    label_time = datetime(2026, 12, 14, 0, 0, 20, tzinfo=timezone.utc)

    book.persist_alert_outcome(
        event_id="a",
        card_id="card_a",
        user_id="user_a",
        label="fraud",
        label_source="alert_reply",
        label_time=label_time,
        penalty_cost=25.0,
    )

    assert connection.labels == [
        ["alert_a", "a", "card_a", "fraud", "alert_reply", label_time]
    ]
    assert connection.support_tickets == [
        [
            "a", "user_a", "card_a", "legit_payment_cancelled", label_time, 25.0,
            "A legitimate payment was cancelled after an alert reply.", "a",
        ]
    ]


def test_equal_decisions_during_a_slow_insert_are_counted_once():
    """A real insert is too fast to show a missing lock: psycopg runs the queries of a connection one by one."""

    class SlowInsert(FakeConnection):
        def execute(self, query, params=None):
            if query.startswith("INSERT"):
                time.sleep(0.2)
            return super().execute(query, params)

    connection = SlowInsert()
    book = DecisionBook(connection, PREFIX)
    book.expect([payment("a", 1)])
    with serve(create_app(book), 0) as port, ThreadPoolExecutor(8) as pool:
        statuses = pool.map(lambda _: post(f"http://127.0.0.1:{port}", "ALLOW", **decision("a"))[1]["status"], range(8))
        assert sorted(statuses) == ["accepted"] + ["repeated"] * 7
    assert len(connection.rows) == 1


def test_a_router_allow_that_was_not_read_yet_still_comes_first():
    connection = FakeConnection()
    book = DecisionBook(connection, PREFIX)
    book.expect([payment("a", 1)])
    connection.router["a"] = "ALLOW"
    with pytest.raises(DecisionConflict, match="already has the decision ALLOW"):
        book.submit("ALERT_USER", DecisionBody(**decision("a")))
    assert connection.rows == [] and book.decision("a") == ("ALLOW", "router")


def test_an_answer_whose_insert_failed_is_not_remembered():
    class FailsOnce(FakeConnection):
        failed = False

        def execute(self, query, params=None):
            if query.startswith("INSERT") and not self.failed:
                self.failed = True
                raise RuntimeError("database gone")
            return super().execute(query, params)

    book = DecisionBook(FailsOnce(), PREFIX)
    book.expect([payment("a", 1)])
    book.submit("ALERT_USER", DecisionBody(**decision("a", "router")))
    cancel = DecisionBody(**decision("a", "user_reply", at="2026-12-14T00:00:20Z"))
    with pytest.raises(RuntimeError, match="database gone"):
        book.submit("CANCEL", cancel)
    assert book.submit("CANCEL", cancel) == "accepted"
    assert [r.action for r in book.due_replies(cancel.at)] == ["CANCEL"]


def test_bad_bodies_are_422_and_other_hosts_are_refused():
    book = DecisionBook(FakeConnection(), PREFIX)
    book.expect([payment("a", 1)])
    good = decision("a")
    bad = [
        {**good, "reason": "  "}, {**good, "reason": "a\x00"}, {**good, "reason": "\ud800"},
        {**good, "event_id": "\ud800"}, {**good, "topic_prefix": "\ud800"}, {**good, "\ud800": 1},
        {**good, "extra": 1}, {**good, "route": "huge"}, {**good, "risk_score": 101},
        {**good, "risk_score": float("nan")}, {**good, "latency_ms": 2**31}, {**good, "decided_by": "me"},
        {**good, "at": "2026-12-14T00:01:00Z"}, {**good, "decided_by": "user_reply"},
        {**good, "decided_by": "user_reply", "at": "2026-12-14T00:01:00"},
    ]
    with serve(create_app(book), 0) as port:
        url = f"http://127.0.0.1:{port}"
        for body in bad:
            assert post(url, "ALLOW", **body)[0] == 422, body
        assert post(url, "ALLOW", raw=b"not json")[0] == 422
        assert post(url, "ALLOW", host="evil.example", **good)[0] == 400
        assert post(url, "ALLOW", host=f"localhost:{port}", **good)[0] == 200


# -- with PostgreSQL ----------------------------------------------------------------


def store_payments(connection, *event_ids):
    for event_id in event_ids:
        connection.execute(
            "INSERT INTO transactions_raw (event_id, event_time, ingest_time, ingest_seq, user_id, card_id,"
            " card_type, amount, currency, channel, merchant_category, merchant_id)"
            " VALUES (%s, %s, %s, (SELECT coalesce(max(ingest_seq), 0) + 1 FROM transactions_raw),"
            " 'u', 'c', 'debit', 1, 'EUR', 'W', 'm', 'm1')",
            [event_id, "2026-12-14T00:00:10Z", "2026-12-14T00:00:10Z"],
        )


@pytest.fixture(scope="module")
def database():
    with temp_database() as settings:
        yield settings


@pytest.fixture
def api(database):
    """(url, book, connection to look at the tables) on an emptied database."""
    with connect(database, autocommit=True) as connection, connect(database, autocommit=True) as look:
        look.execute("TRUNCATE decisions, transactions_raw CASCADE")
        book = DecisionBook(connection, PREFIX)
        with serve(create_app(book), 0) as port:
            yield f"http://127.0.0.1:{port}", book, look


COLUMNS = "event_id, action, decided_by, route, risk_score, model_version, reason, latency_ms, topic_prefix"


def rows(connection):
    return connection.execute(f"SELECT {COLUMNS} FROM decisions ORDER BY decision_id").fetchall()


def test_status_codes_and_stored_rows(api):
    url, book, db = api
    names = ["agent", "fallback", "alerted", "allowed", "open"]
    store_payments(db, *names)
    book.expect([payment(name, seq) for seq, name in enumerate(names, 1)])
    db.execute("INSERT INTO decisions (event_id, decided_at, action, decided_by) VALUES ('allowed', now(), 'ALLOW', 'router')")
    assert book.undecided() == {"agent", "fallback", "alerted", "open"}

    details = {"route": "medium", "risk_score": 1.93, "model_version": "2", "latency_ms": 5120}
    assert post(url, "ALERT_USER", **decision("agent", **details)) == (
        200, {"event_id": "agent", "action": "ALERT_USER", "status": "accepted"})
    assert post(url, "ALERT_USER", **decision("agent", reason="other words"))[1]["status"] == "repeated"
    status, body = post(url, "ALLOW", **decision("agent"))
    assert status == 409 and "ALERT_USER" in body["detail"]
    assert post(url, "ALLOW", **decision("fallback", "fallback_policy"))[0] == 200
    assert post(url, "ALERT_USER", **decision("alerted", "router"))[0] == 200

    assert post(url, "ALLOW", **{**decision("open"), "topic_prefix": "demo2."}) == (
        400, {"detail": "this is run 't.', not 'demo2.'"})
    assert post(url, "ALLOW", **decision("nobody"))[0] == 404
    assert post(url, "BLOCK", **decision("open"))[0] == 422
    assert post(url, "CANCEL", **decision("open"))[0] == 422  # an agent may not cancel
    assert post(url, "ALLOW", **decision("open", "router"))[0] == 422

    at = "2026-12-14T00:01:00Z"
    for name in ("open", "allowed", "fallback"):  # no open alert
        assert post(url, "CANCEL", **decision(name, "user_reply", at=at))[0] == 409
    assert post(url, "CANCEL", **decision("agent", "user_reply", at=at, **details))[0] == 200
    assert post(url, "CANCEL", **decision("agent", "alert_timeout", at=at))[1]["status"] == "repeated"
    assert post(url, "ALLOW", **decision("agent", "user_reply", at=at))[0] == 409
    assert post(url, "ALLOW", **decision("alerted", "alert_timeout", at=at))[0] == 200
    book.due_replies(parse_utc_iso("2026-12-14T00:05:00Z"))
    assert book.undecided() == {"open"}
    post(url, "ALERT_USER", **decision("open"))
    status, body = post(url, "CANCEL", **decision("open", "user_reply", at=at))
    assert status == 409 and "00:05:00" in body["detail"]

    assert rows(db) == [
        ("allowed", "ALLOW", "router", None, None, None, None, None, None),
        ("agent", "ALERT_USER", "agent", "medium", 1.93, "2", "because", 5120, None),
        ("fallback", "ALLOW", "fallback_policy", None, None, None, "because", None, None),
        ("agent", "CANCEL", "user_reply", None, None, None, "because", None, None),
        ("alerted", "ALLOW", "alert_timeout", None, None, None, "because", None, None),
        ("open", "ALERT_USER", "agent", None, None, None, "because", None, None),
    ]
    assert db.execute("SELECT count(*) FROM decisions WHERE decided_at IS NULL").fetchone()[0] == 0


def test_the_same_decision_from_eight_threads(api):
    url, book, db = api
    names = [f"p{i}" for i in range(5)]
    store_payments(db, *names)
    book.expect([payment(name, seq) for seq, name in enumerate(names, 1)])
    with ThreadPoolExecutor(8) as pool:
        for name in names:
            barrier = threading.Barrier(8)

            def send(_):
                barrier.wait()
                return post(url, "ALLOW", **decision(name))[1]["status"]

            assert sorted(pool.map(send, range(8))) == ["accepted"] + ["repeated"] * 7
    assert len(rows(db)) == 5


def test_a_failed_insert_counts_nothing(api):
    url, book, db = api
    book.expect([payment("late", 1)])  # not stored yet: the foreign key refuses the row
    assert post(url, "ALERT_USER", **decision("late"))[0] == 500
    assert book.undecided() == {"late"} and rows(db) == []
    store_payments(db, "late")
    assert post(url, "ALERT_USER", **decision("late"))[1]["status"] == "accepted"
    assert book.undecided() == set() and len(rows(db)) == 1


def test_stuck_and_rejected_queries(api):
    url, book, db = api
    db.execute("TRUNCATE dead_letter_events")
    store_payments(db, "stored", "alerted")
    db.execute("INSERT INTO decisions (event_id, decided_at, action, decided_by) VALUES ('alerted', now(), 'ALERT_USER', 'router')")
    book.expect([payment("stored", 1), payment("alerted", 2), payment("missing", 3)])
    assert book.undecided() == {"stored", "alerted", "missing"}  # a router alert is not an ALLOW
    stuck = book.where_stuck()
    assert "agent" in stuck["stored"] and "worker" in stuck["alerted"] and "ingestion" in stuck["missing"]
    assert book.rejected_payment() is None
    db.execute("INSERT INTO dead_letter_events (received_at, stream, reason_code, error, raw_record) VALUES"
               " (now(), 'user.context.events', 'bad_type', 'x', '{}'), (now(), 'transactions.raw', 'bad_value', 'y', '{}')")
    assert book.rejected_payment() == "bad_value: y"


def test_a_used_database_or_raw_topic_is_refused():
    with temp_database() as settings, temp_topics(STREAMS) as prefix, connect(settings, autocommit=True) as db:
        require_new_run(settings, db, prefix)
        producer = Producer({"bootstrap.servers": settings.kafka_bootstrap_servers, "broker.address.family": "v4"})
        producer.produce(prefix + STREAMS[1], value=b"{}")
        assert producer.flush(30) == 0
        with pytest.raises(LoopError, match="has been used"):
            require_new_run(settings, db, prefix)
        store_payments(db, "old")
        with pytest.raises(LoopError, match="already holds payments"):
            require_new_run(settings, db, prefix)
