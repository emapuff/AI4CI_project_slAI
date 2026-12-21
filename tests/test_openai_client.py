"""OpenAI-compatible LLM client: request format, reply parsing, errors, settings.

No network: a fake ``urlopen`` records the requests and returns prepared bodies.
"""
from __future__ import annotations

import io
import json
import urllib.error

import pytest

from agent.llm import LLMError
from agent.loop import Agent
from agent.openai_client import LLMSettings, OpenAICompatibleLLM, load_llm_settings, parse_reply
from agent.prompt import RESPONSE_SCHEMA
from agent.tools import TOOL_SPECS, LocalTools
from agent.schemas import AgentRequest
from etl.features import FEATURE_NAMES

T = "2026-12-14T10:00:00.000Z"


def payment(eid="txn_now", time=T, seq=100):
    return {"stream": "transactions.raw", "event_id": eid, "card_id": "card_1", "user_id": "user_1",
            "event_time": time, "ingest_time": time, "ingest_seq": seq, "amount": 500.0, "currency": "EUR",
            "channel": "W", "card_type": "debit", "merchant_category": "electronics", "merchant_id": "m1",
            "billing_country": "FR", "shipping_country": "FR", "ip_country": "FR", "device_hash": None}


def request() -> AgentRequest:
    f = {k: None for k in FEATURE_NAMES}
    f.update({"amount": 500.0, "channel": "W", "merchant_category": "electronics", "ctx_observed_1h": False})
    return AgentRequest.build(payment(), f, 1.5, "medium", 2)

KEY = "sk-test-secret-123"


class FakeOpener:
    """Returns the given responses in order; each is a dict (JSON body) or an exception."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests = []

    def __call__(self, req, timeout):
        self.requests.append({
            "url": req.full_url, "method": req.get_method(), "timeout": timeout,
            "headers": {k.lower(): v for k, v in req.header_items()},
            "body": json.loads(req.data) if req.data else None,
        })
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return io.BytesIO(json.dumps(r).encode())


def http_error(code, body="error"):
    return urllib.error.HTTPError("https://llm.example/v1", code, "x", {}, io.BytesIO(body.encode()))


def answer(content=None, tool_calls=None, finish="stop"):
    msg = {"role": "assistant", "content": content}
    if tool_calls:
        msg["tool_calls"] = tool_calls
    return {"choices": [{"message": msg, "finish_reason": finish}]}


def client(opener, **kw):
    s = LLMSettings(base_url="https://llm.example/v1", model="test-model", api_key=KEY, **kw)
    return OpenAICompatibleLLM(s, opener=opener, sleep=lambda _: None)


DECISION = '{"action": "ALERT_USER", "reason": "9x the card average, no context", "unknowns": []}'


# -- request format -----------------------------------------------------------
def test_request_with_tools_has_no_response_format():
    op = FakeOpener(answer(DECISION))
    client(op).chat([{"role": "user", "content": "hi"}], TOOL_SPECS, RESPONSE_SCHEMA)
    r = op.requests[0]
    assert r["url"] == "https://llm.example/v1/chat/completions" and r["method"] == "POST"
    assert r["headers"]["authorization"] == f"Bearer {KEY}"
    assert r["body"]["model"] == "test-model" and r["body"]["temperature"] == 0.0
    assert r["body"]["tools"] == TOOL_SPECS and r["body"]["tool_choice"] == "auto"
    assert "response_format" not in r["body"]   # forcing JSON would block tool calls


def test_final_round_forces_the_answer_schema():
    op = FakeOpener(answer(DECISION))
    client(op).chat([{"role": "user", "content": "hi"}], None, RESPONSE_SCHEMA)
    rf = op.requests[0]["body"]["response_format"]
    assert rf["type"] == "json_schema" and rf["json_schema"]["schema"] == RESPONSE_SCHEMA
    assert "tools" not in op.requests[0]["body"]


def test_json_object_and_none_formats():
    op = FakeOpener(answer(DECISION), answer(DECISION))
    client(op, response_format="json_object").chat([], None, RESPONSE_SCHEMA)
    client(op, response_format="none").chat([], None, RESPONSE_SCHEMA)
    assert op.requests[0]["body"]["response_format"] == {"type": "json_object"}
    assert "response_format" not in op.requests[1]["body"]


def test_extra_body_is_sent_but_cannot_replace_model_or_messages():
    op = FakeOpener(answer(DECISION))
    client(op, extra_body={"reasoning_effort": "low", "model": "other"}).chat([], None, None)
    assert op.requests[0]["body"]["reasoning_effort"] == "low"
    assert op.requests[0]["body"]["model"] == "test-model"


def test_server_that_rejects_response_format_is_retried_without_it_once_and_for_all():
    op = FakeOpener(http_error(400, "response_format not supported"), answer(DECISION), answer(DECISION))
    llm = client(op)
    assert llm.chat([], None, RESPONSE_SCHEMA).content == DECISION
    llm.chat([], None, RESPONSE_SCHEMA)
    assert "response_format" in op.requests[0]["body"]
    assert "response_format" not in op.requests[1]["body"]
    assert "response_format" not in op.requests[2]["body"]


# -- reply parsing ------------------------------------------------------------
def test_tool_calls_are_parsed():
    reply = parse_reply(answer(None, [
        {"id": "c1", "type": "function", "function": {"name": "get_user_history", "arguments": '{"hours": 72}'}},
        {"type": "function", "function": {"name": "get_location_context", "arguments": ""}},
    ]))
    assert reply.content is None
    assert [(c.id, c.name, c.arguments) for c in reply.tool_calls] == [
        ("c1", "get_user_history", {"hours": 72}), ("call_1", "get_location_context", {})]


def test_think_blocks_and_content_parts_are_cleaned():
    assert parse_reply(answer("<think>long reasoning</think>\n" + DECISION)).content == DECISION
    parts = {"choices": [{"message": {"content": [{"type": "text", "text": DECISION}]}}]}
    assert parse_reply(parts).content == DECISION


@pytest.mark.parametrize("data, msg", [
    (answer(None, [{"function": {"name": "x", "arguments": "{bad"}}]), "invalid JSON arguments"),
    (answer(None, [{"function": {"name": "x", "arguments": "[1]"}}]), "not an object"),
    (answer('{"action": "AL', finish="length"), "max_tokens"),
    ({"error": "nope"}, "unexpected response"),
])
def test_unusable_replies_raise(data, msg):
    with pytest.raises(LLMError, match=msg):
        parse_reply(data)


# -- errors and retries -------------------------------------------------------
def test_server_errors_and_timeouts_are_retried():
    op = FakeOpener(http_error(503), TimeoutError("timed out"), answer(DECISION))
    assert client(op).chat([], None, None).content == DECISION
    assert len(op.requests) == 3


def test_retries_run_out_with_llm_error():
    op = FakeOpener(http_error(500), http_error(500), http_error(500))
    with pytest.raises(LLMError, match="HTTP 500"):
        client(op).chat([], None, None)


def test_auth_error_is_not_retried_and_never_shows_the_key():
    op = FakeOpener(http_error(401, f"invalid key {KEY}"))
    with pytest.raises(LLMError) as exc:
        client(op).chat([], None, None)
    assert len(op.requests) == 1
    assert "HTTP 401" in str(exc.value) and KEY not in str(exc.value)


def test_unreachable_server_gives_llm_error():
    op = FakeOpener(*[urllib.error.URLError("connection refused")] * 3)
    with pytest.raises(LLMError, match="cannot reach"):
        client(op).chat([], None, None)


def test_list_models():
    op = FakeOpener({"data": [{"id": "qwen"}, {"id": "gpt-oss-20b"}]})
    assert client(op).list_models() == ["gpt-oss-20b", "qwen"]
    assert op.requests[0]["url"].endswith("/v1/models") and op.requests[0]["method"] == "GET"


# -- settings -----------------------------------------------------------------
def test_env_wins_over_yaml_and_key_comes_only_from_env():
    yaml = {"base_url": "https://yaml.example/v1", "model": "yaml-model", "max_tokens": 1000}
    env = {"SLAI_LLM_BASE_URL": "https://env.example/v1/", "SLAI_LLM_API_KEY": KEY}
    s = load_llm_settings(yaml, env)
    assert (s.base_url, s.model, s.api_key, s.max_tokens) == ("https://env.example/v1", "yaml-model", KEY, 1000)
    assert KEY not in repr(s) and KEY not in repr(OpenAICompatibleLLM(s))


def test_no_endpoint_means_no_llm():
    assert load_llm_settings({"base_url": "", "model": ""}, {}) is None
    assert load_llm_settings(None, {"SLAI_LLM_BASE_URL": "https://x/v1"}) is None   # model missing


def test_key_is_not_sent_unencrypted_to_a_remote_host():
    with pytest.raises(ValueError, match="https"):
        LLMSettings(base_url="http://gpu.university.example/v1", model="m", api_key=KEY)
    LLMSettings(base_url="http://localhost:11434/v1", model="m")                      # local Ollama is fine
    LLMSettings(base_url="http://gpu.university.example/v1", model="m", allow_insecure_http=True)


def test_bad_settings_rejected():
    with pytest.raises(ValueError):
        LLMSettings(base_url="not a url", model="m")
    with pytest.raises(ValueError):
        LLMSettings(base_url="https://x/v1", model="m", response_format="xml")


# -- with the agent loop ------------------------------------------------------
def test_agent_runs_a_tool_round_over_http():
    tools = LocalTools([payment("txn_old", time="2026-12-14T09:00:00Z", seq=5), payment()], [])
    op = FakeOpener(
        answer(None, [{"id": "c1", "type": "function",
                       "function": {"name": "get_user_history", "arguments": '{"hours": 72}'}}]),
        answer(DECISION),
    )
    d = Agent(client(op), tools).decide(request())
    assert d.source == "agent" and d.action == "ALERT_USER"
    second = op.requests[1]["body"]
    assert "tools" not in second and "response_format" in second   # last round: answer only
    roles = [m["role"] for m in second["messages"]]
    assert roles[:2] == ["system", "user"] and "tool" in roles
    assistant = next(m for m in second["messages"] if m["role"] == "assistant")
    assert assistant["tool_calls"][0]["function"]["name"] == "get_user_history"


def test_agent_falls_back_when_the_server_is_down():
    op = FakeOpener(*[urllib.error.URLError("down")] * 3)
    d = Agent(client(op), LocalTools([payment()], [])).decide(request())
    assert d.source == "fallback" and "cannot reach" in d.reason
