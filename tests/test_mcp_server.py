"""T17: the tools over PostgreSQL and over MCP give what ``LocalTools`` gives, and a dead server is no "UNKNOWN"."""

from __future__ import annotations

import asyncio
import json
import socket
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path

import psycopg
import pytest
import uvicorn
from mcp import Client
from mcp.server import MCPServer

from agent.llm import LLMReply, LLMToolCall, ScriptedLLM
from agent.replay import build_agent, load_cases
from agent.tools import LocalTools, ToolError
from etl.loader import dedupe, load_table
from ingestion.contracts import STREAM_CONTEXT, STREAM_TRANSACTIONS, ValidEvent, iso_ms
from ingestion.schemas import validate
from ingestion.sinks.postgres import PostgresEventSink
from live_servers import temp_database
from mcp_server import client as mcp_client
from mcp_server.__main__ import main
from mcp_server.client import McpTools, ToolsUnavailable
from mcp_server.server import build_server, url_path
from mcp_server.tools import PostgresTools
from simulator.clock import parse_utc_iso

REPO = Path(__file__).resolve().parents[1]
RUN = REPO / "out_week3_24h"
NOW = "2026-12-14T10:00:00.000Z"
CARD = "card_t17"
SEQ = 10**9  # far above the reference run's ingest_seq


def _at(**delta) -> str:
    return iso_ms(parse_utc_iso(NOW) + timedelta(**delta))


def _payment(eid: str, seq: int, event_time: str, ingest_time: str, card: str = CARD) -> dict:
    return {"stream": STREAM_TRANSACTIONS, "event_id": eid, "card_id": card, "user_id": "user_t17",
            "event_time": event_time, "ingest_time": ingest_time, "ingest_seq": SEQ + seq, "amount": 100.0,
            "currency": "EUR", "channel": "W", "card_type": "debit", "merchant_category": "electronics",
            "merchant_id": "m1", "billing_country": "FR", "shipping_country": "FR", "ip_country": "FR",
            "device_hash": None, "email_domain": None}


def _context(eid: str, seq: int, event_time: str, ingest_time: str) -> dict:
    return {"stream": STREAM_CONTEXT, "event_id": eid, "card_id": CARD, "user_id": "user_t17",
            "event_time": event_time, "ingest_time": ingest_time, "ingest_seq": SEQ + seq, "event_type": "session",
            "vpn_proxy": True, "vpn_proxy_source": "synthetic", "new_device": False, "device_first_seen": None,
            "login_anomaly": False}


# One card around the payment "t17_now" (seq 100): the same second, a late record, and one older than a week.
MINE_TXNS = [
    _payment("t17_week_old", 1, _at(hours=-200), _at(hours=-200)),
    _payment("t17_old", 10, _at(minutes=-30), _at(minutes=-30)),
    _payment("t17_same_second_before", 99, NOW, NOW),
    _payment("t17_now", 100, NOW, NOW),
    _payment("t17_same_second_after", 101, NOW, NOW),
    _payment("t17_late", 200, _at(minutes=-10), _at(seconds=5)),   # happened before, arrived after
]
MINE_CTX = [
    _context("t17_ctx_before", 98, NOW, NOW),
    _context("t17_ctx_after", 102, NOW, NOW),
    _context("t17_ctx_late", 201, _at(minutes=-10), _at(seconds=5)),
]


def _cutoff(req) -> tuple[str, str, int]:
    return req.card_id, req.score_time, req.ingest_seq


@pytest.fixture(scope="module")
def reference():
    if not (RUN / "transactions.raw.jsonl").exists() or not (REPO / "models" / "CURRENT").exists():
        pytest.skip("reference run or model missing")
    from ml.score import Scorer

    scorer = Scorer.load(REPO / "models")
    requests, local = load_cases(RUN, scorer)
    return scorer, requests, local


@pytest.fixture(scope="module")
def stored(reference):
    """A database with the reference run and the cards of this file, written as ingestion writes them."""
    scorer = reference[0]
    records = dedupe(load_table("transactions", RUN)) + dedupe(load_table("context_events", RUN))
    events = [
        ValidEvent(r["stream"], r["event_id"], r["card_id"], validate(r["stream"], r))
        for r in records + MINE_TXNS + MINE_CTX
    ]
    with temp_database() as settings:
        sink = PostgresEventSink(settings)
        try:
            sink.write(events)
        finally:
            sink.close()
        yield PostgresTools(settings, scorer)


@contextmanager
def running(app, port: int = 0) -> Iterator[str]:
    """An ASGI app on a uvicorn thread; yields its address."""
    sock = socket.create_server(("127.0.0.1", port))
    server = uvicorn.Server(uvicorn.Config(app, log_level="warning", timeout_graceful_shutdown=1))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    thread.start()
    try:
        while not server.started:
            assert thread.is_alive(), "the server did not start"
            time.sleep(0.01)
        yield f"http://127.0.0.1:{sock.getsockname()[1]}"
    finally:
        server.should_exit = True
        thread.join(10)
        sock.close()


@contextmanager
def serving(tools, port: int = 0) -> Iterator[str]:
    """The MCP server of the run ``t17.``; yields its URL."""
    with running(build_server(tools).streamable_http_app(streamable_http_path=url_path("t17.")), port) as address:
        yield address + url_path("t17.")


def _free_port() -> int:
    with socket.create_server(("127.0.0.1", 0)) as sock:
        return sock.getsockname()[1]


def _refusal(tools, event_id: str, cutoff) -> str:
    with pytest.raises(ToolError) as e:
        tools.score_transaction(event_id, *cutoff)
    return str(e.value)


def _refused_ids(req, local) -> list[str]:
    """The payment under review, an unknown id, another card's payment and, if there is one, a later one."""
    mine = local._txns_by_card[req.card_id]
    position = [t["event_id"] for t in mine].index(req.event_id)
    other = next(t for card, txns in local._txns_by_card.items() if card != req.card_id for t in txns)
    return [req.event_id, "txn_unknown", other["event_id"]] + [t["event_id"] for t in mine[position + 1:][:1]]


def _assert_same(tools, local, requests) -> tuple[int, int]:
    """Every tool result, types and order included (hence ``repr``). Returns (scores, later payments) checked.

    In 8 threads: the server calls the tools from any thread, and it is faster.
    """
    with ThreadPoolExecutor(8) as pool:
        counts = list(pool.map(lambda i: _assert_same_for(tools, local, requests[i::8]), range(8)))
    return sum(c[0] for c in counts), sum(c[1] for c in counts)


def _assert_same_for(tools, local, requests) -> tuple[int, int]:
    scored = later = 0
    for req in requests:
        cutoff = _cutoff(req)
        for hours in (1, 24, 168):
            for name in ("get_user_history", "get_location_context"):
                assert repr(getattr(tools, name)(*cutoff, hours)) == repr(getattr(local, name)(*cutoff, hours))
        for payment in local.get_user_history(*cutoff, 168)[-3:]:
            assert repr(tools.score_transaction(payment.event_id, *cutoff)) == repr(
                local.score_transaction(payment.event_id, *cutoff))
            scored += 1
        refused = _refused_ids(req, local)
        later += len(refused) - 3
        for event_id in refused:
            assert _refusal(tools, event_id, cutoff) == _refusal(local, event_id, cutoff)
    return scored, later


# -- over PostgreSQL -------------------------------------------------------------


def test_postgres_tools_equal_local_tools_on_the_reference_run(stored, reference):
    _, requests, local = reference
    scored, later = _assert_same(stored, local, requests)
    assert scored > 0 and later > 0


def test_nothing_that_arrived_at_or_after_the_payment_is_visible(stored):
    cutoff = (CARD, NOW, SEQ + 100)
    local = LocalTools(MINE_TXNS, MINE_CTX, stored._scorer)
    history = stored.get_user_history(*cutoff, 24)
    assert [h.event_id for h in history] == ["t17_old", "t17_same_second_before"]
    assert [c.event_id for c in stored.get_location_context(*cutoff, 24)] == ["t17_ctx_before"]
    assert repr(history) == repr(local.get_user_history(*cutoff, 24))
    assert stored.score_transaction("t17_old", *cutoff) == local.score_transaction("t17_old", *cutoff)
    for event_id in ("t17_now", "t17_same_second_after", "t17_late"):
        assert _refusal(stored, event_id, cutoff) == f"no payment {event_id!r} known at decision time"
    # the rows themselves stop at the cutoff, not only what LocalTools shows of them
    loaded = stored._before(*cutoff)
    for rows in (loaded._transactions, loaded._context_events):
        assert max(r["ingest_seq"] for r in rows) < SEQ + 100


def test_hours_are_clamped(stored):
    cutoff = (CARD, NOW, SEQ + 100)
    for name in ("get_user_history", "get_location_context"):
        tool = getattr(stored, name)
        assert tool(*cutoff, 0) == tool(*cutoff, 1)
        assert tool(*cutoff, 10_000) == tool(*cutoff, 168)
    assert "t17_week_old" not in [h.event_id for h in stored.get_user_history(*cutoff, 10_000)]


def test_a_cutoff_that_is_no_stored_payment_raises_and_names_the_database(stored):
    for call in (lambda: stored.get_user_history(CARD, NOW, SEQ + 555),
                 lambda: stored.get_location_context("card_nobody", NOW, SEQ + 100),
                 lambda: stored.score_transaction("t17_old", CARD, _at(hours=1), SEQ + 100)):
        with pytest.raises(RuntimeError, match="POSTGRES_DB") as e:
            call()
        assert stored._settings.postgres_db in str(e.value)


def test_the_tools_connection_cannot_write(stored):
    with stored._connect() as conn, pytest.raises(psycopg.errors.ReadOnlySqlTransaction):
        conn.execute("INSERT INTO dead_letter_events (received_at, stream, reason_code, error, raw_record)"
                     " VALUES (now(), 's', 'bad_value', 'e', 'r')")


# -- over MCP --------------------------------------------------------------------


def test_over_mcp_the_results_equal_local_tools(stored, reference):
    _, requests, local = reference
    with serving(stored) as url:
        scored, _ = _assert_same(McpTools(url, retry_seconds=5), local, requests[-20:])
        assert scored > 0

        async def listed():
            async with Client(url) as client:
                return (await client.list_tools()).tools

        tools = asyncio.run(listed())
    assert sorted(t.name for t in tools) == ["get_location_context", "get_user_history", "score_transaction"]
    assert all(t.annotations.read_only_hint for t in tools)


@pytest.mark.parametrize("llm_fails", [False, True])
def test_the_llm_receives_the_same_messages_through_mcp(stored, reference, llm_fails):
    scorer, requests, local = reference
    cases = [r for r in requests if local.get_user_history(*_cutoff(r), 168)][-5:]
    assert cases
    with serving(stored) as url:
        for req in cases:
            earlier = local.get_user_history(*_cutoff(req), 168)[-1].event_id
            asked = (
                LLMToolCall("c1", "get_user_history", {"hours": 168}),
                LLMToolCall("c2", "get_location_context", {"hours": 10_000}),
                LLMToolCall("c3", "score_transaction", {"event_id": earlier}),
                LLMToolCall("c4", "score_transaction", {"event_id": req.event_id}),      # refused
                LLMToolCall("c5", "score_transaction", {"event_id": "txn_\ud800"}),      # refused in the client
            )
            final = LLMReply(content="not json" if llm_fails else json.dumps({"action": "ALLOW", "reason": "ok"}))
            seen, decisions = [], []
            for tools in (local, McpTools(url, retry_seconds=5)):
                llm = ScriptedLLM([LLMReply(tool_calls=asked), final])
                decisions.append(build_agent(tools, scorer, llm).decide(req))
                seen.append(llm.calls)
            assert seen[0] == seen[1]
            assert decisions[0] == decisions[1]
            assert [c.ok for c in decisions[1].tool_calls] == [True, True, True, True, True, False, False]


# -- a server that is not there -----------------------------------------------------


class Empty:
    """Tools without a database."""

    def get_user_history(self, card_id, before_time, before_seq, hours=24):
        return []

    def get_location_context(self, card_id, before_time, before_seq, hours=1):
        return []

    def score_transaction(self, event_id, card_id, before_time, before_seq):
        raise ToolError(f"no payment {event_id!r} known at decision time")


def test_a_server_that_starts_late_or_restarts_is_waited_for():
    port = _free_port()
    tools = McpTools(f"http://127.0.0.1:{port}{url_path('t17.')}", retry_seconds=30)
    for _ in ("starts late", "was stopped and started again"):
        stop = threading.Event()

        def serve_later():
            time.sleep(2)
            with serving(Empty(), port):
                stop.wait(60)

        thread = threading.Thread(target=serve_later, daemon=True)
        thread.start()
        try:
            started = time.monotonic()
            assert tools.get_user_history(CARD, NOW, 1) == []
            assert time.monotonic() - started >= 1.5  # it was not there at the first try
        finally:
            stop.set()
            thread.join(20)


def test_a_server_that_is_down_is_not_unknown():
    tools = McpTools(f"http://127.0.0.1:{_free_port()}/mcp", retry_seconds=3)
    started = time.monotonic()
    with pytest.raises(ToolsUnavailable, match="ConnectError") as e:
        tools.get_user_history(CARD, NOW, 1)
    assert time.monotonic() - started >= 3
    assert not isinstance(e.value, Exception)  # agent.loop catches every Exception


def test_a_crashing_tool_is_not_unknown():
    class Crashing(Empty):
        def get_location_context(self, *args):
            raise RuntimeError("boom")

    with serving(Crashing()) as url:
        with pytest.raises(ToolsUnavailable, match="log of the MCP server"):
            McpTools(url, retry_seconds=1).get_location_context(CARD, NOW, 1)


def test_the_agent_lets_tools_unavailable_through_and_goes_on_after_a_refusal(reference):
    scorer, requests, _ = reference
    answer = LLMReply(content=json.dumps({"action": "ALLOW", "reason": "ok"}))
    dead = McpTools(f"http://127.0.0.1:{_free_port()}/mcp", retry_seconds=0)
    llm = ScriptedLLM([answer])
    with pytest.raises(ToolsUnavailable):
        build_agent(dead, scorer, llm).decide(requests[0])
    assert llm.calls == []

    ask = LLMReply(tool_calls=(LLMToolCall("c", "score_transaction", {"event_id": "txn_x"}),))
    with serving(Empty()) as url:
        decision = build_agent(McpTools(url, retry_seconds=5), scorer, ScriptedLLM([ask, answer])).decide(requests[0])
    assert decision.source == "agent"
    assert decision.tool_calls[-1].error == "no payment 'txn_x' known at decision time"


@pytest.mark.parametrize("event_id", ["txn_é", "txn_\ud800"])
def test_a_non_ascii_event_id_is_refused_without_asking_the_server(event_id, monkeypatch):
    tools = McpTools("http://127.0.0.1:1/mcp", retry_seconds=0)
    monkeypatch.setattr(tools, "_call", lambda *a, **k: pytest.fail("the server was asked"))
    assert _refusal(tools, event_id, (CARD, NOW, 1)) == f"no payment {event_id!r} known at decision time"


# -- another server, a proxy, a hang ------------------------------------------------


def _other_version(change: str) -> MCPServer:
    """A server whose history tool is not the one this client knows."""
    server = MCPServer("other", log_level=None)
    if change == "extra field":
        @server.tool()
        def get_user_history(card_id: str, before_time: str, before_seq: int,
                             hours: int = 24) -> list[dict[str, str]]:
            return [{"email_domain": "x"}]
    elif change == "renamed parameter":
        @server.tool()
        def get_user_history(card_id: str, before_time: str, before_ingest_seq: int, hours: int = 24) -> list[str]:
            return []
    else:
        @server.tool(structured_output=False)
        def get_user_history(card_id: str, before_time: str, before_seq: int, hours: int = 24):
            return []
    return server


@pytest.mark.parametrize("change", ["extra field", "renamed parameter", "no structured result"])
def test_a_server_of_another_version_is_not_unknown(change):
    with running(_other_version(change).streamable_http_app()) as address:
        with pytest.raises(ToolsUnavailable):
            McpTools(f"{address}/mcp", retry_seconds=1).get_user_history(CARD, NOW, 1)


def test_the_server_of_another_run_does_not_answer():
    with serving(Empty()) as url:
        assert McpTools(url, retry_seconds=5).get_user_history(CARD, NOW, 1) == []
        other = McpTools(url.replace("/t17./", "/other./"), retry_seconds=1)
        with pytest.raises(ToolsUnavailable, match="close the windows of older runs"):
            other.get_user_history(CARD, NOW, 1)


def test_a_taken_port_is_reported(monkeypatch, capsys):
    monkeypatch.setattr("mcp_server.__main__.server_info", lambda settings: {"database": "none"})
    monkeypatch.setattr("mcp_server.__main__.Scorer.load", lambda: None)
    with socket.create_server(("127.0.0.1", 0)) as sock:
        assert main(["--topic-prefix", "t17.", "--port", str(sock.getsockname()[1])]) == 1
    assert "close the windows of older runs" in capsys.readouterr().err


def test_a_system_proxy_is_not_used(monkeypatch):
    for name in ("HTTP_PROXY", "http_proxy", "ALL_PROXY"):
        monkeypatch.setenv(name, "http://127.0.0.1:9")
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
    with serving(Empty()) as url:
        assert McpTools(url, retry_seconds=1).get_user_history(CARD, NOW, 1) == []


def test_a_server_that_never_answers_times_out(monkeypatch):
    async def stalling(scope, receive, send):
        """Keeps the stream alive and never answers, so only the MCP read timeout ends the wait."""
        if scope["type"] != "http":
            return
        await send({"type": "http.response.start", "status": 200,
                    "headers": [(b"content-type", b"text/event-stream")]})
        while True:
            await send({"type": "http.response.body", "body": b": ping\n\n", "more_body": True})
            await asyncio.sleep(0.1)

    monkeypatch.setattr(mcp_client, "_READ_TIMEOUT_SECONDS", 1.0)
    raised: list[BaseException] = []

    def call(url: str) -> None:
        try:
            McpTools(url, retry_seconds=0).get_user_history(CARD, NOW, 1)
        except BaseException as exc:
            raised.append(exc)

    with running(stalling) as address:
        thread = threading.Thread(target=call, args=(f"{address}/mcp",), daemon=True)  # so a hang fails, not blocks
        thread.start()
        thread.join(40)
        assert not thread.is_alive(), "the call still waits"
    assert isinstance(raised[0], ToolsUnavailable)


def test_a_tool_that_fails_once_is_tried_again():
    class Once(Empty):
        calls = 0

        def get_user_history(self, *args):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("PostgreSQL restarting")
            return []

    tools = Once()
    with serving(tools) as url:
        assert McpTools(url, retry_seconds=5).get_user_history(CARD, NOW, 1) == []
    assert tools.calls == 2
