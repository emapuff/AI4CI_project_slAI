"""The worker between the two queues and the action API.

The API here is a small ``http.server`` that keeps the first decision, as the real one does, and the
consumer is a fake. The last test uses Redpanda and is skipped when it is not running.
"""

from __future__ import annotations

import dataclasses
import json
import socket
import threading
import time
from collections import deque
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest
from confluent_kafka import KafkaException, Producer

import closed_loop.worker
from agent.schemas import AgentDecision, AgentRequest, ToolCall
from closed_loop.worker import Worker, WorkerError, assigned_consumer
from etl.features import FEATURE_NAMES
from infra.settings import load_settings
from routing.router import AGENT_REQUESTS_TOPIC, USER_ALERTS_TOPIC
from tests.live_servers import temp_topics

PREFIX = "demo1."
ALERTS, REQUESTS = PREFIX + USER_ALERTS_TOPIC, PREFIX + AGENT_REQUESTS_TOPIC


def alert(event_id, reason="high risk: score 99"):
    return {"event_id": event_id, "card_id": "card_1", "reason": reason}


def agent_request(event_id):
    return dataclasses.asdict(AgentRequest(
        event_id=event_id, card_id="card_1", user_id="user_1", score_time="2026-12-14T18:00:00.000Z",
        ingest_seq=7, score=1.93, risk_band="medium", model_version=2, payment={"amount": 12.5},
        features={name: None for name in FEATURE_NAMES},
    ))


# -- fakes ---------------------------------------------------------------------


class Crash(Exception):
    pass


class FakeBroker:
    """The two queues and the group's committed offsets. Outlives the worker."""

    def __init__(self, *messages):
        """``messages``: (topic, value) in the order they are delivered."""
        self.log = []
        offsets = {}
        for topic, value in messages:
            offset = offsets[topic] = offsets.get(topic, -1) + 1
            self.log.append((topic, offset, json.dumps(value).encode()))
        self.committed = {}
        self.commits = []


class FakeConsumer:
    """Starts at the committed offsets. ``idle`` is true once every message was handed out."""

    def __init__(self, broker):
        self.broker = broker
        self.waiting = deque(m for m in broker.log if m[1] >= broker.committed.get(m[0], 0))
        self.idle = False

    def poll(self, timeout):
        if not self.waiting:
            self.idle = True
            return None
        topic, offset, value = self.waiting.popleft()
        return SimpleNamespace(error=lambda: None, topic=lambda: topic, partition=lambda: 0,
                               offset=lambda: offset, value=lambda: value)

    def commit(self, offsets, asynchronous):
        assert not asynchronous
        for tp in offsets:
            assert tp.partition == 0
            assert tp.offset == self.broker.committed.get(tp.topic, 0) + 1, "a message was skipped"
            self.broker.committed[tp.topic] = tp.offset
            self.broker.commits.append((tp.topic, tp.offset))
        return offsets


class Api:
    """What the worker may rely on: the first decision stays, the same one again is 200, another 409.

    ``script`` holds answers given before that, one per request: (status, text), or "drop" to close the
    connection without an answer, "garbled" to answer with something that is not HTTP, or a number of seconds to wait before answering as usual.
    """

    def __init__(self, broker=None, script=()):
        self.broker = broker
        self.script = list(script)
        self.requests = []  # (path, body)
        self.statuses = []
        self.committed_at_request = []
        self.decisions = {}

    def answer(self, path, body):
        action = path.rsplit("/", 1)[1]
        first = self.decisions.setdefault(body["event_id"], action)
        if first != action:
            return 409, json.dumps({"detail": f"already decided: {first}"})
        status = "repeated" if any(b["event_id"] == body["event_id"] for _, b in self.requests[:-1]) else "accepted"
        return 200, json.dumps({"event_id": body["event_id"], "action": action, "status": status})


@contextmanager
def served(api, port=0):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            assert self.headers["Content-Type"] == "application/json"
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if api.broker:
                api.committed_at_request.append(dict(api.broker.committed))
            api.requests.append((self.path, body))
            step = api.script.pop(0) if api.script else None
            if step == "garbled":
                self.wfile.write(b"not HTTP\r\n\r\n")
            if step in ("drop", "garbled"):
                self.close_connection = True
                return
            if isinstance(step, float):
                time.sleep(step)
                step = None
            status, text = step or api.answer(self.path, body)
            api.statuses.append(status)
            try:
                self.send_response(status)
                self.send_header("Content-Length", str(len(text.encode())))
                self.end_headers()
                self.wfile.write(text.encode())
            except OSError:
                pass  # the worker gave up waiting

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    thread = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class FakeAgent:
    def __init__(self, action="ALLOW", source="agent", reason="looks normal", seconds=0.0):
        self.action, self.source, self.reason, self.seconds = action, source, reason, seconds
        self.asked = []

    def decide(self, request):
        self.asked.append(request)
        time.sleep(self.seconds)
        return AgentDecision(request.event_id, self.action, self.reason, source=self.source,
                             tool_calls=(ToolCall("get_user_history", {}, ok=True),))


def work(broker, api_url, agent=None, **kwargs):
    consumer = FakeConsumer(broker)
    kwargs.setdefault("should_stop", lambda: consumer.idle)
    kwargs.setdefault("model_version", 2)
    Worker(consumer, agent or FakeAgent(), api_url, topic_prefix=PREFIX, **kwargs).run()


# -- tests ---------------------------------------------------------------------


@pytest.mark.parametrize("source, decided_by", [("agent", "agent"), ("fallback", "fallback_policy")])
def test_both_message_kinds_with_their_exact_bodies(caplog, source, decided_by):
    broker = FakeBroker((ALERTS, alert("txn_high")), (REQUESTS, agent_request("txn_medium")))
    api = Api(broker)
    agent = FakeAgent("ALLOW", source, "9x the usual amount", seconds=0.05)
    caplog.set_level("INFO", "closed_loop.worker")
    with served(api) as url:
        work(broker, url, agent)

    (alert_path, alert_body), (agent_path, agent_body) = api.requests
    assert alert_path == "/actions/ALERT_USER"
    assert alert_body == {"event_id": "txn_high", "topic_prefix": PREFIX, "decided_by": "router",
                          "reason": "high risk: score 99"}
    latency = agent_body.pop("latency_ms")
    assert isinstance(latency, int) and 45 <= latency < 5000
    assert agent_path == "/actions/ALLOW"
    assert agent_body == {"event_id": "txn_medium", "topic_prefix": PREFIX, "decided_by": decided_by,
                          "reason": "9x the usual amount", "route": "medium", "risk_score": 1.93,
                          "model_version": "2"}
    assert agent.asked == [AgentRequest(**agent_request("txn_medium"))]
    # nothing is committed before the API has answered for that message
    assert api.committed_at_request == [{}, {ALERTS: 1}]
    assert broker.commits == [(ALERTS, 1), (REQUESTS, 1)]
    lines = [r.getMessage() for r in caplog.records]
    assert lines[0].startswith("txn_high: ALERT_USER by router, tools none, ")
    assert lines[1].startswith(f"txn_medium: ALLOW by {source}, tools get_user_history, ")


def test_a_reason_postgresql_cannot_store_is_sent_cleaned():
    class StrictApi(Api):
        def answer(self, path, body):
            body["reason"].encode("utf-8")  # fails on a lone surrogate
            assert "\x00" not in body["reason"]
            return super().answer(path, body)

    broker = FakeBroker((REQUESTS, agent_request("txn_1")), (ALERTS, alert("txn_2", "a\x00b\udc80")))
    api = StrictApi()
    with served(api) as url:
        work(broker, url, FakeAgent(reason="a\x00b\udc80"), retry_seconds=2)
    assert [body["reason"] for _, body in api.requests] == ["a�b�"] * 2
    assert broker.committed == {REQUESTS: 1, ALERTS: 1}


@pytest.mark.parametrize("second, status", [("ALLOW", 200), ("ALERT_USER", 409)])
def test_a_crash_between_sending_and_committing(caplog, second, status):
    class CrashingConsumer(FakeConsumer):
        def commit(self, offsets, asynchronous):
            raise Crash

    broker = FakeBroker((REQUESTS, agent_request("txn_1")), (REQUESTS, agent_request("txn_2")))
    api = Api()
    with served(api) as url:
        with pytest.raises(Crash):
            Worker(CrashingConsumer(broker), FakeAgent("ALLOW"), url, topic_prefix=PREFIX, model_version=2).run()
        assert broker.committed == {}
        work(broker, url, FakeAgent(second))

    assert [body["event_id"] for _, body in api.requests] == ["txn_1", "txn_1", "txn_2"]
    assert api.statuses == [200, status, 200]
    assert api.decisions["txn_1"] == "ALLOW"  # the first decision stays
    assert broker.committed == {REQUESTS: 2}
    assert ("already decided: ALLOW" in caplog.text) == (status == 409)


@pytest.mark.parametrize("status, text", [
    (400, '{"detail": "this is run \'demo2.\'"}'),
    (404, '{"detail": "no such payment"}'),
    (422, '{"detail": "bad body"}'),
    (500, "Internal Server Error"),
    (201, "not what the API answers"),
])
def test_any_other_status_stops_the_worker_without_a_commit(status, text):
    broker = FakeBroker((ALERTS, alert("txn_1")), (ALERTS, alert("txn_2")))
    api = Api(script=[(status, text)])
    with served(api) as url, pytest.raises(WorkerError) as error:
        work(broker, url)
    assert f"answered {status} for txn_1: {text}" in str(error.value)
    assert len(api.requests) == 1  # no retry
    assert broker.committed == {}


def test_an_api_that_comes_up_later_gets_the_decision_once():
    broker, api, agent = FakeBroker((REQUESTS, agent_request("txn_1"))), Api(), FakeAgent()
    port = free_port()
    failures = []

    def run():
        try:
            work(broker, f"http://127.0.0.1:{port}", agent, retry_seconds=30)
        except BaseException as exc:
            failures.append(exc)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    time.sleep(3)  # longer than Windows takes to refuse a connection (2 s), so the first try has failed
    assert broker.committed == {} and thread.is_alive()
    with served(api, port):
        thread.join(20)
    assert not thread.is_alive() and not failures
    assert [body["event_id"] for _, body in api.requests] == ["txn_1"]
    assert len(agent.asked) == 1
    assert broker.committed == {REQUESTS: 1}


def test_an_api_that_never_comes_up_stops_the_worker():
    broker, api = FakeBroker((ALERTS, alert("txn_1"))), Api(script=["drop"] * 100)
    started = time.monotonic()
    with served(api) as url, pytest.raises(WorkerError, match="no answer from .* for 1 s"):
        work(broker, url, retry_seconds=1)
    assert time.monotonic() - started >= 1
    assert len(api.requests) > 1
    assert broker.committed == {}


@pytest.mark.parametrize("step", ["drop", "garbled", 1.0], ids=["connection cut", "not HTTP", "timeout"])
def test_a_lost_answer_is_asked_for_again(monkeypatch, step):
    monkeypatch.setattr(closed_loop.worker, "REQUEST_TIMEOUT", 0.3)
    broker = FakeBroker((ALERTS, alert("txn_1")))
    api = Api(broker, script=[step])
    with served(api) as url:
        work(broker, url)
    assert len(api.requests) == 2
    assert api.committed_at_request == [{}, {}]
    assert broker.committed == {ALERTS: 1}


def test_asked_to_stop_while_the_api_is_away():
    broker = FakeBroker((ALERTS, alert("txn_1")))
    asked = iter([False])  # keep going for the first message, then stop
    work(broker, f"http://127.0.0.1:{free_port()}", should_stop=lambda: next(asked, True))
    assert broker.committed == {}


def test_a_system_proxy_is_not_used(monkeypatch):
    for name in ("no_proxy", "NO_PROXY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HTTP_PROXY", f"http://127.0.0.1:{free_port()}")
    monkeypatch.setenv("http_proxy", f"http://127.0.0.1:{free_port()}")
    broker = FakeBroker((ALERTS, alert("txn_1")))
    with served(Api()) as url:
        work(broker, url, retry_seconds=0)
    assert broker.committed == {ALERTS: 1}


class Unavailable(BaseException):
    """Stands for ``mcp_server.client.ToolsUnavailable``."""


@pytest.mark.parametrize("error", [Unavailable, KeyboardInterrupt])
def test_a_base_exception_from_the_agent_ends_run(error):
    class FailingAgent:
        def decide(self, request):
            raise error

    broker = FakeBroker((REQUESTS, agent_request("txn_1")), (ALERTS, alert("txn_2")))
    api = Api()
    with served(api) as url, pytest.raises(error):
        work(broker, url, FailingAgent())
    assert (api.requests, broker.commits) == ([], [])


def test_a_consumer_error_stops_the_worker():
    class FailingConsumer:
        def poll(self, timeout):
            return SimpleNamespace(error=lambda: "partition lost")

    with pytest.raises(KafkaException, match="partition lost"):
        Worker(FailingConsumer(), FakeAgent(), "http://127.0.0.1:1", topic_prefix=PREFIX, model_version=2).run()


def test_a_failed_commit_stops_the_worker():
    class RefusingConsumer(FakeConsumer):
        def commit(self, offsets, asynchronous):
            return [SimpleNamespace(error="commit refused")]

    broker = FakeBroker((ALERTS, alert("txn_1")), (ALERTS, alert("txn_2")))
    api = Api()
    with served(api) as url, pytest.raises(KafkaException, match="commit refused"):
        consumer = RefusingConsumer(broker)
        Worker(consumer, FakeAgent(), url, topic_prefix=PREFIX, model_version=2,
               should_stop=lambda: consumer.idle).run()
    assert len(api.requests) == 1


def test_a_request_of_another_model_is_not_decided():
    broker, api, agent = FakeBroker((REQUESTS, agent_request("txn_1"))), Api(), FakeAgent()
    with served(api) as url, pytest.raises(WorkerError, match="model v2.*has v3.*restart"):
        work(broker, url, agent, model_version=3)
    assert (agent.asked, api.requests, broker.commits) == ([], [], [])


@pytest.mark.parametrize("topic, value", [
    (ALERTS, b"not json"),
    (ALERTS, b'{"event_id": "txn_1"}'),
    (ALERTS, b"[]"),
    (REQUESTS, b'{"event_id": "txn_1"}'),
    (REQUESTS, json.dumps({**agent_request("txn_1"), "risk_band": "high"}).encode()),
    (REQUESTS, None),
])
def test_a_message_that_cannot_be_read_stops_the_worker(topic, value):
    broker = FakeBroker()
    broker.log = [(topic, 4, value)]
    with pytest.raises(WorkerError, match=f"{topic} partition 0 offset 4"):
        work(broker, "http://127.0.0.1:1", retry_seconds=0)
    assert broker.commits == []


def test_a_restarted_consumer_goes_on_at_the_committed_offset():
    with temp_topics([USER_ALERTS_TOPIC, AGENT_REQUESTS_TOPIC]) as prefix:
        settings = load_settings()
        producer = Producer({"bootstrap.servers": settings.kafka_bootstrap_servers})

        def send(queue, value):
            producer.produce(prefix + queue, json.dumps(value).encode(), partition=1)
            assert producer.flush(30) == 0

        def run(url, expected, agent=None):
            consumer = assigned_consumer(settings, prefix)
            try:
                assert len(consumer.assignment()) == 6  # at once: with subscribe() it would still be empty
                deadline = time.monotonic() + 30
                Worker(consumer, agent or FakeAgent(), url, topic_prefix=prefix, model_version=2,
                       should_stop=lambda: len(api.requests) >= expected or time.monotonic() > deadline).run()
            finally:
                consumer.close()

        class FailingAgent:
            def decide(self, request):
                raise Crash

        send(AGENT_REQUESTS_TOPIC, agent_request("txn_2"))
        api = Api()
        with served(api) as url:
            with pytest.raises(Crash):
                run(url, 1, FailingAgent())
            send(USER_ALERTS_TOPIC, alert("txn_1"))
            run(url, 2)  # nothing committed: the request comes again, and both queues are read
            send(USER_ALERTS_TOPIC, alert("txn_3"))
            run(url, 3)
        assert sorted(body["event_id"] for _, body in api.requests[:2]) == ["txn_1", "txn_2"]
        assert [body["event_id"] for _, body in api.requests[2:]] == ["txn_3"]
