"""The closed loop as it is run by hand: its five commands as processes, on a throwaway database and topics.

Needs PostgreSQL and Redpanda, and is skipped without them. The LLM is a fake on 127.0.0.1; its ``reason``
is a hash of every message it received, so wrong or empty tool results change the ``decisions`` table.
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import yaml
from confluent_kafka import Producer

from agent.openai_client import client_from_config
from agent.replay import build_agent, load_cases
from infra.postgres import connect
from infra.settings import REPO_ROOT, Settings
from ingestion.__main__ import build_parser
from ingestion.contracts import STREAM_CONTEXT, STREAM_TRANSACTIONS, STREAMS, VALIDATED_TOPIC
from ingestion.schemas import storable_text
from ml.score import Scorer
from routing.router import AGENT_REQUESTS_TOPIC, USER_ALERTS_TOPIC, Router
from simulator.context_stream import generate as context_generate
from simulator.engine import SimulationEngine
from simulator.profiles import load_yaml
from simulator.scenarios import build_handlers
from tests.live_servers import temp_database, temp_topics

TOPICS = [*STREAMS, VALIDATED_TOPIC, USER_ALERTS_TOPIC, AGENT_REQUESTS_TOPIC]
FILES = ("transactions.raw.jsonl", "user.context.events.jsonl", "ground_truth.jsonl")
MODEL = "fake-model"
KEY = "dummy-key"  # set for every process, so that the real one of .env is never used
RUN_SECONDS = 300.0  # about 30 s when nothing is killed, about a minute when everything is


class FakeLLM:
    """``POST /chat/completions``: a valid decision that depends on all the messages."""

    def __init__(self) -> None:
        self.requests: list[tuple[str, str, str]] = []  # (path, Authorization, model)
        requests = self.requests

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                requests.append((self.path, self.headers.get("Authorization"), payload["model"]))
                digest = hashlib.sha256(json.dumps(payload["messages"], sort_keys=True).encode()).hexdigest()
                answer = {"action": "ALERT_USER" if int(digest[0], 16) % 2 else "ALLOW", "reason": f"saw {digest}"}
                body = json.dumps(
                    {"choices": [{"message": {"content": json.dumps(answer)}, "finish_reason": "stop"}]}
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args: object) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def env(self) -> dict[str, str]:
        return {"SLAI_LLM_BASE_URL": self.url, "SLAI_LLM_MODEL": MODEL, "LLMHUB_API_KEY": KEY}


@pytest.fixture
def llm() -> Iterator[FakeLLM]:
    fake = FakeLLM()
    yield fake
    fake.server.shutdown()
    fake.server.server_close()


def environment(settings: Settings, tmp_path: Path, llm: FakeLLM) -> dict[str, str]:
    return {
        **os.environ,
        **llm.env(),
        "POSTGRES_DB": settings.postgres_db,
        "POSTGRES_HOST": settings.postgres_host,
        "KAFKA_BOOTSTRAP_SERVERS": settings.kafka_bootstrap_servers,
        "LAKE_URI": str(tmp_path / "lake"),
        "NO_PROXY": "127.0.0.1,localhost",
    }


def write_config(tmp_path: Path, *, replies: bool = False) -> Path:
    """Six busy minutes: about 290 payments, a few of them medium and high risk.

    Without replies no attack is stopped, so a live run has the same payments as an offline run. With replies,
    40% of the users miss the alert, so that legitimate payments are cancelled too.
    """
    cfg = load_yaml(REPO_ROOT / "config" / "simulator.yaml")
    cfg["engine"].update(start_time="2026-12-14T18:00:00Z", duration_hours=0.1, n_cardholders=300)
    cfg["transactions"]["rate_multiplier"] = 50.0
    cfg["fraud_scenarios"]["fraud_rate"] = 0.05
    cfg["user_feedback"]["no_response_probability"] = 0.4 if replies else 1.0
    path = tmp_path / "simulator.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


def free_port() -> int:
    with socket.create_server(("127.0.0.1", 0)) as sock:
        return sock.getsockname()[1]


class Processes:
    """``python -m ...`` subprocesses, each with a log file."""

    def __init__(self, directory: Path, env: dict[str, str]) -> None:
        self.directory, self.env = directory, env
        self.running: dict[str, subprocess.Popen] = {}

    def start(self, name: str, *arguments: str) -> None:
        with (self.directory / f"{name}.log").open("a", encoding="utf-8") as log:
            self.running[name] = subprocess.Popen(
                [sys.executable, "-m", *arguments], cwd=REPO_ROOT, env=self.env, stdout=log, stderr=subprocess.STDOUT
            )

    def kill(self, name: str) -> None:
        process = self.running.pop(name)
        process.kill()
        process.wait(30)

    def check_alive(self) -> None:
        """Without this, a service that died would leave the simulator waiting for 900 s."""
        for name, process in self.running.items():
            if name != "simulate":
                assert process.poll() is None, f"{name} stopped with exit code {process.returncode}"

    def logs(self) -> str:
        return "".join(
            f"\n--- {path.name}\n{path.read_text(encoding='utf-8', errors='replace')[-3000:]}"
            for path in sorted(self.directory.glob("*.log"))
        )


@contextmanager
def processes(directory: Path, env: dict[str, str]) -> Iterator[Processes]:
    running = Processes(directory, env)
    try:
        yield running
    except BaseException:
        print(running.logs())
        raise
    finally:
        for name in list(running.running):
            running.kill(name)


class Loop:
    """The five commands of one run."""

    def __init__(self, procs: Processes, prefix: str, config: Path, *, no_llm: bool) -> None:
        self.procs, self.prefix = procs, prefix
        api_port, mcp_port = free_port(), free_port()
        self.commands = {
            "ingestion": ["ingestion", "run", "--topic-prefix", prefix, "--group-id", prefix + "ingestion",
                          "--poll-seconds", "0.01"],
            "routing": ["routing", "run", "--topic-prefix", prefix, "--group-id", prefix + "router"],
            "mcp_server": ["mcp_server", "--topic-prefix", prefix, "--port", str(mcp_port)],
            "worker": ["closed_loop", "work", "--topic-prefix", prefix, "--api-url", f"http://127.0.0.1:{api_port}",
                       "--mcp-url", f"http://127.0.0.1:{mcp_port}", *(["--no-llm"] if no_llm else [])],
            "simulate": ["closed_loop", "simulate", "--topic-prefix", prefix, "--config", str(config),
                         "--output", str(procs.directory / "live"), "--port", str(api_port)],
        }

    def start(self, *names: str, extra: tuple[str, ...] = ()) -> None:
        for name in names or self.commands:
            self.procs.start(name, *self.commands[name], *extra)

    def finish(self) -> None:
        """Wait for the simulator to end its run."""
        deadline = time.monotonic() + RUN_SECONDS
        simulate = self.procs.running["simulate"]
        while simulate.poll() is None:
            self.procs.check_alive()
            assert time.monotonic() < deadline, f"the simulator did not finish in {RUN_SECONDS:.0f} s"
            time.sleep(0.2)
        assert simulate.returncode == 0, f"simulate ended with exit code {simulate.returncode}"


def offline_run(config: Path, directory: Path) -> Path:
    cfg = load_yaml(config)
    SimulationEngine.from_config(
        cfg,
        scenarios=build_handlers(cfg["fraud_scenarios"]),
        context_generator=context_generate,
        output_dir=directory,
    ).run()
    return directory


def assert_same_files(live: Path, offline: Path) -> None:
    for name in FILES:
        assert (live / name).read_bytes() == (offline / name).read_bytes(), name


def offline_router(directory: Path) -> dict:
    """event_id -> Routed, as the router sees the two streams: merged in arrival order."""
    records = [
        {**json.loads(line), "stream": stream}
        for stream in (STREAM_TRANSACTIONS, STREAM_CONTEXT)
        for line in (directory / f"{stream}.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    records.sort(key=lambda r: r["ingest_seq"])
    return {r.event_id: r for r in Router(Scorer.load()).process(records)}


def offline_agent(directory: Path, llm_env: dict[str, str] | None) -> tuple[dict, bool]:
    """event_id -> AgentDecision of the medium payments, and whether any of them had an earlier payment."""
    scorer = Scorer.load()
    requests, tools = load_cases(directory, scorer)
    client = None
    if llm_env is not None:
        client = client_from_config(load_yaml(REPO_ROOT / "config" / "simulator.yaml")["agent"]["llm"], env=llm_env)
    agent = build_agent(tools, scorer, client)
    history = any(tools.get_user_history(r.card_id, r.score_time, r.ingest_seq) for r in requests)
    return {r.event_id: agent.decide(r) for r in requests}, history


def stored_decisions(settings: Settings) -> list[tuple]:
    """The first decision of each payment, without the answers to alerts."""
    with connect(settings) as conn:
        return conn.execute(
            "SELECT event_id, decided_by, action, route, risk_score, model_version, reason FROM decisions"
            " WHERE decided_by NOT IN ('user_reply', 'alert_timeout')"
        ).fetchall()


def test_live_run_matches_the_offline_run(tmp_path: Path, llm: FakeLLM) -> None:
    config = write_config(tmp_path)
    with temp_database() as settings, temp_topics(TOPICS) as prefix:
        with processes(tmp_path, environment(settings, tmp_path, llm)) as procs:
            loop = Loop(procs, prefix, config, no_llm=False)
            loop.start()
            loop.finish()
            rows = stored_decisions(settings)
            sent = list(llm.requests)

            offline = offline_run(config, tmp_path / "offline")
            assert_same_files(tmp_path / "live", offline)

            routed = offline_router(offline)
            decisions, history = offline_agent(offline, llm.env())
            medium = {e for e, r in routed.items() if r.action is None}
            assert medium and history, "the run must have medium payments whose tools return something"
            assert set(decisions) == medium
            assert sent == [("/chat/completions", f"Bearer {KEY}", MODEL)] * len(medium)

            # The table has the router's rows anyway; only the summary shows what reached the engine.
            alerts = sum(r.action == "ALERT_USER" for r in routed.values())
            assert alerts and f"router/ALERT_USER={alerts} " in (tmp_path / "simulate.log").read_text("utf-8")

            assert sorted(row[0] for row in rows) == sorted(routed)  # exactly one decision per payment
            for event_id, decided_by, action, route, risk_score, model_version, reason in rows:
                expected = routed[event_id]
                if event_id in medium:
                    agent = decisions[event_id]
                    assert agent.source == "agent"
                    wanted = ("agent", agent.action, storable_text(agent.reason))
                else:
                    wanted = ("router", expected.action, expected.reason)
                assert (decided_by, action, reason) == wanted, event_id
                assert (route, model_version) == (expected.route, str(expected.model_version)), event_id
                assert float(risk_score) == pytest.approx(expected.score, abs=0.006), event_id


def kill_and_restart(loop: Loop, settings: Settings) -> None:
    """Kill everything but the simulator in the middle of the run, and start it again."""
    procs = loop.procs
    deadline = time.monotonic() + RUN_SECONDS
    with connect(settings, autocommit=True) as conn:
        while conn.execute("SELECT count(*) FROM decisions").fetchone()[0] < 30:
            procs.check_alive()
            assert procs.running["simulate"].poll() is None and time.monotonic() < deadline
            time.sleep(0.05)
    for name in ("ingestion", "routing", "worker", "mcp_server"):
        procs.kill(name)
    assert procs.running["simulate"].poll() is None, "the run ended before anything was killed"
    loop.start("ingestion", extra=("--resume",))
    loop.start("routing", "worker", "mcp_server")


def test_components_killed_and_restarted_change_nothing(tmp_path: Path, llm: FakeLLM) -> None:
    """Takes about a minute: Kafka waits 45 s before it hands over the partitions of a killed consumer."""
    config = write_config(tmp_path)
    with temp_database() as settings, temp_topics(TOPICS) as prefix:
        with processes(tmp_path, environment(settings, tmp_path, llm)) as procs:
            loop = Loop(procs, prefix, config, no_llm=True)
            loop.start()
            kill_and_restart(loop, settings)
            loop.finish()
            rows = stored_decisions(settings)

    offline = offline_run(config, tmp_path / "offline")
    assert_same_files(tmp_path / "live", offline)
    expected = {e: ("router", r.action) for e, r in offline_router(offline).items() if r.action is not None}
    decisions, _ = offline_agent(offline, None)
    expected.update({e: ("fallback_policy", d.action) for e, d in decisions.items()})
    assert sorted(row[0] for row in rows) == sorted(expected)
    assert {row[0]: (row[1], row[2]) for row in rows} == expected
    assert not llm.requests


def test_user_replies_stop_attacks_and_survive_restarts(tmp_path: Path, llm: FakeLLM) -> None:
    """T20 on the real services: the same run twice, the second time with everything killed (about a minute)."""
    config = write_config(tmp_path, replies=True)
    outputs = []
    for restart in (False, True):
        directory = tmp_path / f"restart_{restart}"
        directory.mkdir()
        with temp_database() as settings, temp_topics(TOPICS) as prefix:
            with processes(directory, environment(settings, directory, llm)) as procs:
                loop = Loop(procs, prefix, config, no_llm=True)
                loop.start()
                if restart:
                    kill_and_restart(loop, settings)
                loop.finish()
                with connect(settings) as conn:
                    labels = conn.execute("SELECT event_id, label, label_source FROM labels").fetchall()
                    answers = conn.execute(
                        "SELECT event_id, action, decided_by FROM decisions"
                        " WHERE decided_by IN ('user_reply', 'alert_timeout')"
                    ).fetchall()
                    tickets = conn.execute("SELECT event_id, reason FROM support_tickets").fetchall()
        files = {path.name: path.read_bytes() for path in (directory / "live").glob("*.jsonl")}
        alerts = [json.loads(line) for line in files["alert_outcomes.jsonl"].splitlines()]
        assert {a["outcome"] for a in alerts} == {"confirmed", "cancelled", "uncertain"}
        # one answer per alert; without a reply the timeout cancels the payment
        assert sorted(answers) == sorted(
            (a["event_id"], a["response_action"] or "CANCEL", a["resolved_by"]) for a in alerts
        )
        missed = [(a["event_id"], "alert_timeout") for a in alerts if a["outcome"] == "uncertain" and not a["is_fraud"]]
        assert missed and sorted(tickets) == sorted(missed)
        written = [json.loads(line) for line in files["labels.alerts.jsonl"].splitlines()]
        assert sorted(labels) == sorted((r["event_id"], r["label"], r["label_source"]) for r in written)
        assert len(written) == len(alerts)
        outputs.append(files)
    assert outputs[0] == outputs[1]

    def frauds(truth: bytes) -> int:
        return sum(json.loads(line)["is_fraud"] for line in truth.splitlines())

    offline = offline_run(config, tmp_path / "offline")
    assert frauds(outputs[0]["ground_truth.jsonl"]) < frauds((offline / "ground_truth.jsonl").read_bytes())


def test_wrong_starts_exit_with_a_message(tmp_path: Path, llm: FakeLLM) -> None:
    assert build_parser().parse_args(["run"]).poll_seconds == 1.0
    config = write_config(tmp_path)
    with temp_database() as settings, temp_topics(TOPICS) as prefix:
        env = environment(settings, tmp_path, llm)

        def error_of(*arguments: str) -> str:
            done = subprocess.run(
                [sys.executable, "-m", "closed_loop", *arguments],
                cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=120,
            )
            assert done.returncode == 1, done.stderr
            assert "Traceback" not in done.stderr, done.stderr
            return done.stderr.strip().splitlines()[-1]

        def simulate(topic_prefix: str, port: int) -> str:
            return error_of("simulate", "--topic-prefix", topic_prefix, "--config", str(config),
                            "--output", str(tmp_path / "live"), "--port", str(port))

        missing = f"test-loop-none-{secrets.token_hex(4)}."
        assert "error: missing topics" in simulate(missing, free_port())
        assert "error: missing topics" in error_of("work", "--topic-prefix", missing, "--no-llm")

        with socket.create_server(("127.0.0.1", 0)) as taken:
            port = taken.getsockname()[1]
            message = simulate(prefix, port)
        assert message.startswith("error: ") and str(port) in message, message

        producer = Producer({"bootstrap.servers": settings.kafka_bootstrap_servers, "broker.address.family": "v4"})
        producer.produce(prefix + STREAM_TRANSACTIONS, value=b"{}")
        assert producer.flush(30) == 0
        assert "has been used" in simulate(prefix, free_port())
    assert not (tmp_path / "live").exists()
