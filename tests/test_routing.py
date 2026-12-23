"""T16 traffic router and T15 routing-tier latency.

The PostgreSQL and Redpanda tests use a throwaway database and uniquely named topics, and are skipped
when the server is not running. The crash tests also run without any server, on the fakes below.
"""

from __future__ import annotations

import dataclasses
import json
import math
import secrets
import shutil
import time
from collections import Counter, deque
from contextlib import contextmanager, nullcontext
from itertools import count, zip_longest
from pathlib import Path
from types import SimpleNamespace
from zlib import crc32

import numpy as np
import psycopg
import pytest
from confluent_kafka import Consumer, KafkaException, TopicPartition
from confluent_kafka.admin import AdminClient, NewTopic
from psycopg import sql

import routing.service
from agent.replay import load_cases
from agent.schemas import PAYMENT_FIELDS, AgentRequest
from etl.features import TXN_STREAM
from etl.loader import load_table
from etl.pipeline import build_features
from infra.migrate import MIGRATIONS_DIR, apply_migrations
from infra.postgres import connect
from infra.settings import load_settings
from ingestion.contracts import VALIDATED_TOPIC
from ingestion.order_checkpoint import PostgresOrderCheckpoint
from ingestion.pipeline import IngestionPipeline
from ingestion.sinks.kafka import ValidatedTopicSink
from ingestion.sinks.memory import MemoryDeadLetterSink
from ingestion.sinks.postgres import PostgresEventSink
from ingestion.sources import JsonlSource
from ml.score import Scorer
from routing.__main__ import main
from routing.latency import load_records, under_load, verdict
from routing.router import AGENT_REQUESTS_TOPIC, USER_ALERTS_TOPIC, Router
from routing.service import RoutingError, RoutingService, open_service

SOURCE = Path(__file__).resolve().parents[1] / "out_week3_24h"


@pytest.fixture(scope="module")
def records():
    return load_records(SOURCE)


@pytest.fixture(scope="module")
def scorer():
    return Scorer.load()


def with_scores(scorer, score_many):
    """The real bands with made-up scores."""
    fixed = Scorer(model=None, meta=scorer.meta)
    fixed.score_many = score_many
    return fixed


def route(scorer, records, batch_size):
    router = Router(scorer)
    return [r for i in range(0, len(records), batch_size) for r in router.process(records[i : i + batch_size])]


# -- router -------------------------------------------------------------------


def test_router_equals_the_offline_pipeline(records, scorer):
    routed = route(scorer, records, 500)
    rows = build_features(load_table("transactions", SOURCE), load_table("context_events", SOURCE))
    scores = [float(s) for s in scorer.score_many(rows)]
    assert [(r.event_id, r.score) for r in routed] == [(row["event_id"], s) for row, s in zip(rows, scores)]

    bands = {row["event_id"]: scorer.risk_band(s) for row, s in zip(rows, scores)}
    assert Counter(bands.values()).keys() == {"low", "medium", "high"}
    action = {"low": "ALLOW", "medium": None, "high": "ALERT_USER"}
    queue = {"low": None, "medium": AGENT_REQUESTS_TOPIC, "high": USER_ALERTS_TOPIC}
    assert [(r.action, r.queue) for r in routed] == [(action[b], queue[b]) for b in bands.values()]

    requests = [AgentRequest(**json.loads(json.dumps(r.message))) for r in routed if r.route == "medium"]
    cases, _ = load_cases(SOURCE, scorer)
    assert requests == cases


def test_alert_describes_its_payment(records, scorer):
    source = next(r for r in records if r["stream"] == TXN_STREAM)
    source = {**source, "event_time": "2026-12-13T23:59:00.000Z"}  # late, so that it differs from ingest_time
    [alert] = Router(with_scores(scorer, lambda rows: np.array([99.0]))).process([source])
    assert (alert.route, alert.action, alert.queue, alert.card_id) == ("high", "ALERT_USER", USER_ALERTS_TOPIC, source["card_id"])
    assert alert.message == {
        "event_id": source["event_id"], "card_id": source["card_id"], "user_id": source["user_id"],
        "score_time": source["ingest_time"], "score": 99.0, "risk_band": "high",
        "model_version": scorer.meta["version"], "reason": alert.reason,
        "payment": {name: source[name] for name in PAYMENT_FIELDS},
    }


def test_batch_size_repeats_and_restarts_change_nothing(records, scorer):
    part = records[:1500]
    expected = route(scorer, part, len(part))
    assert {r.route for r in expected} == {"low", "medium", "high"}
    assert route(scorer, part, 1) == expected
    assert route(scorer, part, 7) == expected

    # delivered twice in a row, and a stretch published again after an ingestion restart
    twice = [r for record in part[:900] for r in (record, record)] + part[600:]
    assert route(scorer, twice, 7) == expected

    restarted = Router(scorer)
    restarted.warm(part[:800])
    tail = restarted.process(part[600:])  # the overlap was routed before the restart
    assert tail == expected[-len(tail):]
    assert len(tail) == sum(r["stream"] == TXN_STREAM for r in part[800:])


def test_same_event_id_in_both_streams_is_not_a_repeat(records, scorer):
    payment = next(r for r in records if r["stream"] == TXN_STREAM)
    context = next(r for r in records if r["stream"] != TXN_STREAM)
    routed = Router(scorer).process([{**context, "event_id": payment["event_id"]}, payment])
    assert [r.event_id for r in routed] == [payment["event_id"]]


@pytest.mark.parametrize("threshold, below, at", [("medium", "low", "medium"), ("high", "medium", "high")])
def test_a_score_on_the_threshold_belongs_to_the_higher_band(records, scorer, threshold, below, at):
    value = scorer.meta["risk_bands"][threshold]
    fixed = with_scores(scorer, lambda rows: np.array([np.nextafter(value, 0), value]))
    payments = [r for r in records if r["stream"] == TXN_STREAM][:2]
    assert [r.route for r in Router(fixed).process(payments)] == [below, at]


# -- service: crashes and restarts ----------------------------------------------


class Crash(Exception):
    pass


class FakeBroker:
    """``events.validated`` with 3 partitions, the stored offsets and the queues. Outlives the router."""

    def __init__(self, records):
        self.log = {0: [], 1: [], 2: []}
        for record in records:
            self.log[crc32(record["card_id"].encode()) % 3].append(json.dumps(record))
        self.first_offset = 0
        self.offsets = {}
        self.queued = []


class FakeConsumer:
    def __init__(self, broker):
        self.broker = broker
        self.waiting = deque()

    def list_topics(self, topic, timeout):
        return SimpleNamespace(topics={topic: SimpleNamespace(partitions=self.broker.log)})

    def committed(self, partitions, timeout):
        return [TopicPartition(tp.topic, tp.partition, self.broker.offsets.get(tp.partition, -1001)) for tp in partitions]

    def get_watermark_offsets(self, tp, timeout):
        return self.broker.first_offset, len(self.broker.log[tp.partition])

    def assign(self, partitions):
        logs = [
            [
                SimpleNamespace(error=lambda: None, partition=lambda p=tp.partition: p, offset=lambda o=o: o,
                                value=lambda v=value: v)
                for o, value in enumerate(self.broker.log[tp.partition])
                if o >= tp.offset
            ]
            for tp in partitions
        ]
        self.waiting.extend(m for group in zip_longest(*logs) for m in group if m is not None)

    def poll(self, timeout):
        return self.waiting.popleft() if self.waiting else None

    def consume(self, limit, timeout):
        return [self.waiting.popleft() for _ in range(min(limit, 99, len(self.waiting)))]

    def commit(self, offsets, asynchronous):
        for tp in offsets:
            assert tp.offset > self.broker.offsets.get(tp.partition, 0), "offsets must never move backwards"
            self.broker.offsets[tp.partition] = tp.offset
        return offsets


class FakeProducer:
    def __init__(self, broker):
        self.broker = broker

    def produce(self, topic, key, value, on_delivery):
        self.broker.queued.append((topic, key, json.loads(value)))

    def flush(self, timeout):
        return 0


class FakeDatabase:
    """The ``decisions`` table: the first router decision of an event stays."""

    def __init__(self):
        self.decisions = {}
        self.latencies_ms = []

    def transaction(self):
        return nullcontext()

    def execute(self, _, params=None):
        if params is None:
            return []  # the start-up check: no other run in this database
        self.latencies_ms.append(params[1])
        for event_id, action, route, score, *_ in zip(*params[3:]):
            self.decisions.setdefault(event_id, (event_id, action, route, score))


def crash_in_second_batch(service, step):
    """Make ``service`` fail just before ``step`` of its second routed batch, or halfway through it."""
    name = step.removesuffix(" halfway")
    original, calls = getattr(service, name), count(1)

    def crashing(work, *args):
        if work and next(calls) == 2:  # batches that only rebuild the state have no work here
            if step != name:
                original(work[: len(work) // 2], *args)
            raise Crash(step)
        return original(work, *args)

    setattr(service, name, crashing)


STEPS = ["_store", "_publish", "_publish halfway", "_commit"]


def run_with_crashes(start, steps, idle):
    for step in steps:
        with pytest.raises(Crash), start() as service:
            crash_in_second_batch(service, step)
            service.run(stop_when_idle=idle)


def check_results(decisions, queued, expected):
    """Every payment decided once or queued at least once, exactly as in an uninterrupted run."""
    assert sorted(decisions) == sorted((r.event_id, r.action, r.route, r.score) for r in expected if r.action)
    messages = {(r.queue, r.event_id): (r.card_id, r.message) for r in expected if r.queue}
    for topic, key, value in queued:
        assert messages[topic, value["event_id"]] == (key, value)
    assert {(topic, value["event_id"]) for topic, _, value in queued} == messages.keys()


@pytest.mark.parametrize("steps", [[], *([s] for s in STEPS), STEPS], ids=lambda s: " then ".join(s) or "none")
def test_crash_and_restart_give_the_uninterrupted_result(records, scorer, steps):
    broker = FakeBroker(records[:1200] + records[1000:2500])  # ingestion restarted: 200 records come twice
    database = FakeDatabase()

    def start():
        return nullcontext(RoutingService(Router(scorer), FakeConsumer(broker), FakeProducer(broker), database))

    run_with_crashes(start, steps, idle=0)
    with start() as service:
        service.run(stop_when_idle=0)

    check_results(database.decisions.values(), broker.queued, route(scorer, records[:2500], 500))
    assert broker.offsets == {p: len(log) for p, log in broker.log.items()}


@pytest.mark.parametrize("first_offset, committed", [(5, {}), (0, {0: 10_000})])
def test_refuses_to_start_when_records_were_deleted(records, scorer, first_offset, committed):
    broker = FakeBroker(records[:100])
    broker.first_offset, broker.offsets = first_offset, committed
    service = RoutingService(Router(scorer), FakeConsumer(broker), FakeProducer(broker), FakeDatabase())
    with pytest.raises(RoutingError, match="records were deleted"):
        service.run(stop_when_idle=0)


@pytest.mark.parametrize("error, waiting", [("broker down", 0), (None, 1)])
def test_undelivered_messages_stop_the_service_before_the_commit(records, scorer, error, waiting):
    class FailingProducer(FakeProducer):
        def produce(self, topic, key, value, on_delivery):
            on_delivery(error, None)

        def flush(self, timeout):
            return waiting

    broker = FakeBroker(records[:100])
    all_high = with_scores(scorer, lambda rows: np.full(len(rows), 99.0))
    service = RoutingService(Router(all_high), FakeConsumer(broker), FailingProducer(broker), FakeDatabase())
    with pytest.raises(RoutingError, match="not delivered"):
        service.run(stop_when_idle=0)
    assert broker.offsets == {}


def test_a_consumer_error_stops_the_service(records, scorer):
    class FailingConsumer(FakeConsumer):
        def consume(self, limit, timeout):
            return [*super().consume(limit, timeout), SimpleNamespace(error=lambda: "partition lost")]

    broker = FakeBroker(records[:100])
    service = RoutingService(Router(scorer), FailingConsumer(broker), FakeProducer(broker), FakeDatabase())
    with pytest.raises(KafkaException, match="partition lost"):
        service.run(stop_when_idle=0)
    assert broker.offsets == {}


def test_latency_includes_the_scoring_time(records, scorer):
    def slow(rows):
        time.sleep(0.06)
        return np.zeros(len(rows))

    broker, database = FakeBroker(records[:100]), FakeDatabase()
    service = RoutingService(Router(with_scores(scorer, slow)), FakeConsumer(broker), FakeProducer(broker), database)
    service.run(stop_when_idle=0)
    assert min(database.latencies_ms) >= 50
    assert service.p95_latency_ms() == max(database.latencies_ms)


@pytest.mark.parametrize("latencies, p95", [({}, None), ({1: 95, 50: 5}, 1), ({1: 94, 50: 6}, 50)])
def test_p95_of_the_service(latencies, p95):
    service = RoutingService(None, None, None, None)
    service.latencies_ms.update(latencies)
    assert service.p95_latency_ms() == p95


# -- service: real PostgreSQL and Redpanda ----------------------------------------


@pytest.fixture
def database():
    """Settings for an empty throwaway database."""
    base = load_settings()
    try:
        admin = connect(base, autocommit=True, connect_timeout=2)
    except psycopg.OperationalError as exc:
        pytest.skip(f"PostgreSQL not reachable: {exc}")
    name = f"slai_test_routing_{secrets.token_hex(4)}"
    with admin:
        admin.execute(sql.SQL("CREATE DATABASE {} TEMPLATE template0").format(sql.Identifier(name)))
        try:
            yield dataclasses.replace(base, postgres_db=name)
        finally:
            admin.execute(sql.SQL("DROP DATABASE {} WITH (FORCE)").format(sql.Identifier(name)))


@pytest.fixture
def topic_prefix():
    """Prefix of throwaway topics; the consumer group is ``<prefix>router``."""
    admin = AdminClient({"bootstrap.servers": load_settings().kafka_bootstrap_servers})
    try:
        admin.list_topics(timeout=3)
    except KafkaException as exc:
        pytest.skip(f"Redpanda not reachable: {exc}")
    prefix = f"test-routing-{secrets.token_hex(4)}."
    topics = [prefix + t for t in (VALIDATED_TOPIC, USER_ALERTS_TOPIC, AGENT_REQUESTS_TOPIC)]
    try:
        for created in admin.create_topics([NewTopic(t, 3, 1) for t in topics]).values():
            created.result(30)
        yield prefix
    finally:
        for deleted in admin.delete_topics(topics).values():
            deleted.result(30)
        for deleted in admin.delete_consumer_groups([prefix + "router"]).values():
            try:
                deleted.result(30)
            except KafkaException:
                pass  # the test ended before the group existed


def ingest(settings, limit, *sinks):
    """Store the first records of the run (and publish them), like ``python -m ingestion load``."""
    with connect(settings) as conn:
        apply_migrations(conn)
    source = JsonlSource([SOURCE])
    pipeline = IngestionPipeline([PostgresEventSink(settings), *sinks], MemoryDeadLetterSink())
    pipeline.process(source.poll(limit))
    pipeline.close()
    source.close()


def read_topic(settings, topic):
    consumer = Consumer({"bootstrap.servers": settings.kafka_bootstrap_servers, "group.id": "unused",
                         "enable.auto.commit": False})
    try:
        partitions = [TopicPartition(topic, p, 0) for p in consumer.list_topics(topic, timeout=30).topics[topic].partitions]
        total = sum(consumer.get_watermark_offsets(tp, timeout=30)[1] for tp in partitions)
        consumer.assign(partitions)
        messages = []
        while len(messages) < total:
            batch = consumer.consume(total - len(messages), 10)
            assert batch, f"only {len(messages)} of {total} messages"
            messages += [(m.key().decode(), json.loads(m.value())) for m in batch]
        return messages
    finally:
        consumer.close()


def test_migration_003_keeps_scores_exact_and_one_router_decision(database, tmp_path):
    for name in ("001_core_schema.sql", "002_ingestion_order_checkpoints.sql"):
        shutil.copy(MIGRATIONS_DIR / name, tmp_path)
    insert = "INSERT INTO decisions (event_id, decided_at, action, decided_by, risk_score) VALUES ('t1', now(), 'ALLOW', %s, %s)"
    with connect(database, autocommit=True) as conn:
        apply_migrations(conn, tmp_path)
        conn.execute(
            "INSERT INTO transactions_raw (event_id, event_time, ingest_time, ingest_seq, user_id, card_id, card_type,"
            " amount, currency, channel, merchant_category, merchant_id)"
            " VALUES ('t1', now(), now(), 1, 'u', 'c', 'debit', 1, 'EUR', 'W', 'retail', 'm')"
        )
        conn.execute(insert, ("ml_baseline", 12.34))
        assert "003_router_decisions" in apply_migrations(conn)

        score = 0.3989123456789
        conn.execute(insert, ("router", score))
        with pytest.raises(psycopg.errors.UniqueViolation):
            conn.execute(insert, ("router", score))
        conn.execute(insert, ("agent", score))
        for bad in (-0.1, 100.1, math.nan):
            with pytest.raises(psycopg.errors.CheckViolation):
                conn.execute(insert, ("agent", bad))
        stored = conn.execute("SELECT decided_by, risk_score FROM decisions ORDER BY decision_id").fetchall()
    assert stored == [("ml_baseline", 12.34), ("router", score), ("agent", score)]


def test_payments_of_another_database_stop_the_service(database, records, scorer):
    broker = FakeBroker(records[:100])
    with connect(database) as conn:
        apply_migrations(conn)
        service = RoutingService(Router(scorer), FakeConsumer(broker), FakeProducer(broker), conn)
        with pytest.raises(RoutingError, match="POSTGRES_DB"):
            service.run(stop_when_idle=0)
    assert (broker.queued, broker.offsets) == ([], {})


@pytest.mark.parametrize("filled_by", ["run", "load"])
def test_refuses_the_database_of_another_run_with_the_same_seed(database, records, scorer, filled_by):
    ingest(database, 1000)  # the event_ids of run "b." exist here too, so the foreign key is satisfied
    own, other = FakeBroker(records[:1000]), FakeBroker(records[:1000])

    def start(prefix, broker):
        with connect(database) as conn:
            service = RoutingService(
                Router(scorer), FakeConsumer(broker), FakeProducer(broker), conn, topic_prefix=prefix
            )
            service.run(stop_when_idle=0)
            return decisions()  # on another connection: they must be committed by now

    def decisions():
        with connect(database) as conn:
            return conn.execute(
                "SELECT * FROM decisions WHERE decided_by = 'router' ORDER BY decision_id"
            ).fetchall()

    with connect(database) as conn:  # decisions of others have no prefix, and say nothing about the run
        conn.execute(
            "INSERT INTO decisions (event_id, decided_at, action, decided_by)"
            " SELECT event_id, now(), 'ALLOW', 'agent' FROM transactions_raw LIMIT 1"
        )
    if filled_by == "run":  # leaves a checkpoint; `load --topics` does not, there the router's decisions tell
        PostgresOrderCheckpoint(database, "a.", "ingestion").close()
    else:
        start("a.", own)
    before = decisions()
    with pytest.raises(RoutingError, match="database of another run"):
        start("b.", other)
    assert (decisions(), other.queued, other.offsets) == (before, [], {})

    expected = sum(r.action is not None for r in route(scorer, records[:1000], 500))
    assert len(start("a.", own)) == expected
    own.offsets.clear()  # as after a crash before the first commit
    assert len(start("a.", own)) == expected


def test_round_trip_with_crashes(database, topic_prefix, records, scorer, monkeypatch, capsys):
    ingest(database, 3000, ValidatedTopicSink(database.kafka_bootstrap_servers, topic_prefix=topic_prefix))

    monkeypatch.setattr(routing.service, "BATCH_SIZE", 200)
    group = topic_prefix + "router"
    run_with_crashes(lambda: open_service(database, topic_prefix=topic_prefix, group_id=group), STEPS, idle=10)
    monkeypatch.setenv("POSTGRES_DB", database.postgres_db)
    command = ["run", "--topic-prefix", topic_prefix, "--group-id", group, "--stop-when-idle", "3"]
    assert main(command) == 0
    assert "p95 decision latency" in capsys.readouterr().out

    expected = route(scorer, records[:3000], 500)
    with connect(database) as conn:
        rows = conn.execute(
            "SELECT event_id, action, route, risk_score, decided_by, model_version, latency_ms, reason FROM decisions"
        ).fetchall()
    assert {row[4:6] for row in rows} == {("router", str(scorer.meta["version"]))}
    assert all(row[6] >= 1 and row[7] for row in rows)
    queued = [
        (topic, key, value)
        for topic in (USER_ALERTS_TOPIC, AGENT_REQUESTS_TOPIC)
        for key, value in read_topic(database, topic_prefix + topic)
    ]
    check_results([row[:4] for row in rows], queued, expected)

    # everything is committed: one more start routes nothing
    assert main(command) == 0
    assert "low=0 medium=0 high=0" in capsys.readouterr().out


# -- latency ----------------------------------------------------------------------


def test_load_latency_counts_the_waiting():
    class SlowRouter:
        def process(self, batch):
            time.sleep(0.001 * len(batch))

    # 1500 payments arrive in about 0.15 s and need 1.5 s of work: the last one waits for all others
    slow = under_load(SlowRouter(), [{"stream": TXN_STREAM}] * 1500, rate=10_000)
    assert slow["latency_ms"]["max"] > 1000
    assert slow["latency_ms"]["p50"] > 300
    assert slow["backlog_at_end"] > 1000
    assert not slow["kept_up"]


def test_load_test_of_a_fast_router():
    class FastRouter:
        def __init__(self):
            self.records = []

        def process(self, batch):
            self.records += batch

    router = FastRouter()
    records = [{"stream": TXN_STREAM if i % 5 else "user.context.events", "i": i} for i in range(1000)]
    result = under_load(router, records, rate=2000)
    assert router.records == records  # every record once, in order
    assert result["payments"] == 800
    assert result["latency_ms"]["p50"] < 50
    assert result["kept_up"]


@pytest.mark.parametrize("p95, backlog, result", [
    (100, 500, "PASS"), (300, 0, "PASS"), (301, 0, "FAIL"), (1, 501, "FAIL: 501 records were still undecided"),
])
def test_verdict(p95, backlog, result):
    assert verdict(p95, backlog).startswith(result)
