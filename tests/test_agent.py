"""T18 agent: contract, tools cutoff, UNKNOWN handling, tool loop, fallback."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent.context import describe_case
from agent.fallback import cost_rule
from agent.llm import LLMError, LLMReply, LLMToolCall, ScriptedLLM
from agent.loop import Agent, AgentConfig
from agent.schemas import AgentDecision, AgentRequest
from agent.tools import TOOL_SPECS, LocalTools, ToolError
from etl.features import FEATURE_NAMES

REPO = Path(__file__).resolve().parents[1]
T = "2026-12-14T10:00:00.000Z"


def ts(hms: str) -> str:
    return f"2026-12-14T{hms}.000Z"


def payment(eid="txn_now", time=T, seq=100, card="card_1", **kw):
    p = {"stream": "transactions.raw", "event_id": eid, "card_id": card, "user_id": "user_1",
         "event_time": time, "ingest_time": time, "ingest_seq": seq, "amount": 500.0, "currency": "EUR",
         "channel": "W", "card_type": "debit", "merchant_category": "electronics", "merchant_id": "m1",
         "billing_country": "FR", "shipping_country": "FR", "ip_country": "FR", "device_hash": None}
    p.update(kw)
    return p


def context(eid, time, seq, card="card_1", vpn=False, new_device=False, anomaly=False):
    return {"stream": "user.context.events", "event_id": eid, "card_id": card, "user_id": "user_1",
            "event_time": time, "ingest_time": time, "ingest_seq": seq, "event_type": "session",
            "vpn_proxy": vpn, "new_device": new_device, "login_anomaly": anomaly}


def features(**kw):
    f = {k: None for k in FEATURE_NAMES}
    f.update({"amount": 500.0, "channel": "W", "merchant_category": "electronics", "txn_count_10m": 0,
              "txn_count_1h": 0, "txn_count_24h": 0, "amount_sum_1h": 0.0, "amount_sum_24h": 0.0,
              "distinct_merchants_1h": 0, "ctx_observed_1h": False, "ctx_events_24h": 0})
    f.update(kw)
    return f


def request(score=1.5, pay=None, **feat) -> AgentRequest:
    return AgentRequest.build(pay or payment(), features(**feat), score, "medium", 2)


def answer(action="ALLOW", reason="usual pattern", unknowns=()):
    return LLMReply(content=json.dumps({"action": action, "reason": reason, "unknowns": list(unknowns)}))


# -- contract -----------------------------------------------------------------

def test_request_keeps_only_features_so_labels_never_reach_the_llm():
    row = {**features(), "event_id": "txn_now", "label": "fraud", "is_fraud": 1,
           "label_time": T, "label_source": "fraud_report", "score_time": T, "ingest_seq": 100}
    r = AgentRequest.build(payment(), row, 1.0, "medium", 2)
    assert set(r.features) == set(FEATURE_NAMES)
    assert r.ingest_seq == 100


def test_request_turns_empty_strings_into_none_and_keeps_false_and_zero():
    r = request(ctx_vpn_proxy_1h="", ctx_observed_1h=False, txn_count_1h=0)
    assert r.features["ctx_vpn_proxy_1h"] is None
    assert r.features["ctx_observed_1h"] is False
    assert r.features["txn_count_1h"] == 0


def test_only_medium_band_reaches_the_agent():
    with pytest.raises(ValueError):
        AgentRequest.build(payment(), features(), 5.0, "high", 2)


@pytest.mark.parametrize("action", ["CANCEL", "FREEZE_CARD", ""])
def test_decision_rejects_actions_the_agent_may_not_take(action):
    with pytest.raises(ValueError):
        AgentDecision("txn_now", action, "reason")  # type: ignore[arg-type]


def test_decision_needs_a_reason():
    with pytest.raises(ValueError):
        AgentDecision("txn_now", "ALLOW", "  ")


# -- tools: cutoff by arrival order ------------------------------------------

def tools_with_same_second_arrivals() -> LocalTools:
    txns = [payment("txn_old", ts("09:30:00"), 10), payment("txn_now", T, 100),
            payment("txn_later", T, 101), payment("txn_other_card", ts("09:59:00"), 50, card="card_2")]
    ctx = [context("ctx_before", T, 99, vpn=True), context("ctx_after", T, 102, new_device=True),
           context("ctx_too_old", ts("07:00:00"), 5)]
    return LocalTools(txns, ctx)


def test_tools_see_only_what_arrived_before_the_payment_even_in_the_same_second():
    tools = tools_with_same_second_arrivals()
    hist = tools.get_user_history("card_1", T, 100, hours=24)
    assert [h.event_id for h in hist] == ["txn_old"]
    ctx = tools.get_location_context("card_1", T, 100, hours=1)
    assert [c.event_id for c in ctx] == ["ctx_before"]


def test_tools_respect_the_window_and_the_card():
    tools = tools_with_same_second_arrivals()
    assert tools.get_location_context("card_1", T, 100, hours=24)[0].event_id == "ctx_too_old"
    assert tools.get_user_history("card_2", T, 100, hours=24)[0].event_id == "txn_other_card"
    assert tools.get_user_history("card_1", T, 100, hours=0) == tools.get_user_history("card_1", T, 100, hours=1)


def test_score_transaction_does_not_reveal_later_payments_or_other_cards():
    tools = tools_with_same_second_arrivals()
    errors = []
    for eid in ("txn_later", "txn_does_not_exist", "txn_other_card"):
        with pytest.raises(ToolError) as e:
            tools.score_transaction(eid, "card_1", T, 100)
        errors.append(str(e.value).replace(eid, "X"))
    assert len(set(errors)) == 1


def test_llm_cannot_score_another_cards_payment():
    from agent.tools import run_tool
    with pytest.raises(ToolError):
        run_tool(tools_with_same_second_arrivals(), "score_transaction", {"event_id": "txn_other_card"},
                 "card_1", T, 100)


def test_history_shows_event_ids_the_llm_can_score():
    case = describe_case(request(), tools_with_same_second_arrivals().get_user_history("card_1", T, 100), [])
    assert "txn_old" in case.text


def test_request_rejects_another_payments_feature_row():
    with pytest.raises(ValueError):
        AgentRequest.build(payment("txn_a"), {**features(), "event_id": "txn_b"}, 1.0, "medium", 2)
    with pytest.raises(ValueError):
        AgentRequest.build(payment("txn_a"), {**features(), "event_id": "txn_a", "card_id": "card_9"}, 1.0, "medium", 2)


def test_tools_do_not_change_the_records():
    txns, ctx = [payment("txn_old", ts("09:30:00"), 10)], [context("ctx_before", T, 99)]
    before = json.dumps([txns, ctx], sort_keys=True)
    tools = LocalTools(txns, ctx)
    tools.get_user_history("card_1", T, 100)
    tools.get_location_context("card_1", T, 100)
    assert json.dumps([txns, ctx], sort_keys=True) == before


# -- UNKNOWN handling ----------------------------------------------------------

def test_missing_context_is_unknown_not_no():
    case = describe_case(request(), history=[], context=[])
    assert "last 1 h: UNKNOWN" in case.text
    assert "VPN/proxy no" not in case.text
    assert "account context (last 1 h)" in case.unknowns
    assert "device" in case.unknowns            # no device_hash on the payment
    assert "physical location" in case.unknowns  # web payment, card not present
    assert "card history" in case.unknowns       # no earlier payment


def test_observed_context_is_reported_as_facts():
    req = request(ctx_observed_1h=True, ctx_vpn_proxy_1h=True, ctx_new_device_1h=False, ctx_login_anomaly_1h=False)
    case = describe_case(req, history=[], context=[])
    assert "VPN/proxy yes, new device no, login anomaly no" in case.text
    assert "account context (last 1 h)" not in case.unknowns


def test_csv_strings_read_like_typed_values():
    typed = request(ctx_observed_1h=True, ctx_vpn_proxy_1h=True, card_amount_mean=100.0, amount_to_card_mean=5.0)
    text = request(ctx_observed_1h="True", ctx_vpn_proxy_1h="True", card_amount_mean="100.0", amount_to_card_mean="5.0")
    assert describe_case(typed, [], []).text == describe_case(text, [], []).text


def test_failed_lookup_is_unknown():
    case = describe_case(request(), history=None, context=None)
    assert "lookup failed" in case.text
    assert any("lookup" in u for u in case.unknowns)


def test_card_present_payment_has_no_unknown_location():
    case = describe_case(request(pay=payment(channel="C", device_hash="dev_1")), [], [])
    assert "physical location" not in case.unknowns
    assert "device" not in case.unknowns


# -- the loop --------------------------------------------------------------------

def agent(llm, tools=None, **cfg) -> Agent:
    return Agent(llm, tools or tools_with_same_second_arrivals(), AgentConfig(**cfg))


def test_one_call_decision_from_the_llm():
    llm = ScriptedLLM([answer("ALERT_USER", "9x the usual amount", ["device"])])
    d = agent(llm).decide(request())
    assert (d.action, d.source, d.reason) == ("ALERT_USER", "agent", "9x the usual amount")
    assert "account context (last 1 h)" in d.unknowns and d.unknowns.count("device") == 1
    assert d.tools_used == ["get_user_history", "get_location_context"]  # prefetch
    assert llm.calls[0]["tools"] == TOOL_SPECS
    sent = llm.calls[0]["messages"][1]["content"]
    assert "UNKNOWN" in sent and "txn_later" not in sent and "ctx_after" not in sent


def test_tool_round_uses_the_request_card_and_cutoff():
    llm = ScriptedLLM([
        LLMReply(tool_calls=(LLMToolCall("c1", "get_location_context", {"hours": 1, "card_id": "card_2"}),)),
        answer("ALLOW", "VPN alone is not enough"),
    ])
    d = agent(llm).decide(request())
    assert d.source == "agent" and d.tools_used[-1] == "get_location_context"
    tool_msg = llm.calls[1]["messages"][-2]
    assert tool_msg["role"] == "tool" and "VPN/proxy yes" in tool_msg["content"]   # ctx_before of card_1
    assert "new device yes" not in tool_msg["content"]                              # ctx_after is later
    assert llm.calls[1]["tools"] is None                                             # last round: no tools


def test_code_fenced_json_is_accepted():
    llm = ScriptedLLM([LLMReply(content='```json\n{"action": "allow", "reason": "ok"}\n```')])
    assert agent(llm).decide(request()).action == "ALLOW"


@pytest.mark.parametrize("reply", [
    answer("CANCEL", "looks bad"),
    LLMReply(content="I think it is fine"),
    LLMReply(content='{"action": "ALLOW", "reason": ""}'),
    LLMReply(content='{"action": "ALLOW", "reason": null}'),
    LLMReply(content='{"action": ["ALLOW"], "reason": "ok"}'),
    LLMReply(content='{"action": "ALLOW", "reason": "ok", "unknowns": [1, 2]}'),
    LLMReply(content='{"action": "ALLOW", "reason": "ok", "confidence": 0.9}'),
    LLMReply(content=None),
    LLMError("timeout"),
    RuntimeError("connection refused"),
])
def test_any_invalid_answer_falls_back(reply):
    d = agent(ScriptedLLM([reply])).decide(request())
    assert d.source == "fallback" and d.action in ("ALLOW", "ALERT_USER")
    assert "fallback" in d.reason


def test_tools_after_the_last_round_fall_back():
    ask = LLMReply(tool_calls=(LLMToolCall("c", "get_user_history", {"hours": 48}),))
    d = agent(ScriptedLLM([ask, ask])).decide(request())
    assert d.source == "fallback"


def test_unknown_tool_and_broken_backend_become_unknown_not_a_crash():
    class Broken(LocalTools):
        def get_location_context(self, *a, **k):
            raise ConnectionError("MCP server down")

    llm = ScriptedLLM([LLMReply(tool_calls=(LLMToolCall("c", "delete_card", {}),)), answer()])
    d = agent(llm, tools=Broken([], [])).decide(request())
    assert d.source == "agent"
    failed = {c.name: c.error for c in d.tool_calls if not c.ok}
    assert "MCP server down" in failed["get_location_context"] and "unknown tool" in failed["delete_card"]
    assert "account context (last 24 h) lookup" in d.unknowns


def test_follow_up_tool_results_respect_max_items():
    txns = [payment(f"txn_{i:03d}", ts(f"09:{i // 60:02d}:{i % 60:02d}"), i) for i in range(50)]
    llm = ScriptedLLM([LLMReply(tool_calls=(LLMToolCall("c", "get_user_history", {"hours": 24}),)), answer()])
    agent(llm, tools=LocalTools(txns, []), max_items=5).decide(request(pay=payment(seq=1000)))
    first = llm.calls[0]["messages"][1]["content"]
    follow_up = llm.calls[1]["messages"][-2]["content"]
    for text in (first, follow_up):
        assert "newest 5 of 50" in text and "txn_049" in text and "txn_044" not in text


def test_replay_does_not_count_missing_truth_as_legit():
    from agent.replay import summarize
    r1, r2 = request(pay=payment("txn_a")), request(pay=payment("txn_b"))
    ds = [AgentDecision("txn_a", "ALERT_USER", "x"), AgentDecision("txn_b", "ALERT_USER", "x")]
    out = summarize(ds, [r1, r2], {"txn_a": True}, None)
    assert out["no_truth"] == 1 and out["legit_cases"] == 0 and out["fraud_cases"] == 1


def test_without_llm_the_cost_rule_decides():
    d = agent(None).decide(request())
    assert d.source == "fallback" and "no LLM configured" in d.reason


def test_cost_rule():
    # 1% of EUR 500 = EUR 5 expected loss > EUR 1 + 0.99 * 0.1 * 25 = EUR 3.475
    assert cost_rule(request(score=1.0))[0] == "ALERT_USER"
    assert cost_rule(request(score=0.5))[0] == "ALLOW"   # EUR 2.50 < EUR 3.49


# -- on the committed 24-hour run ------------------------------------------------

@pytest.mark.skipif(not (REPO / "out_week3_24h" / "transactions.raw.jsonl").exists()
                    or not (REPO / "models" / "CURRENT").exists(), reason="reference run or model missing")
def test_replay_on_the_reference_run():
    from agent.replay import build_agent, load_cases
    from ml.score import Scorer

    scorer = Scorer.load(REPO / "models")
    requests, tools = load_cases(REPO / "out_week3_24h", scorer)
    assert requests and all(r.risk_band == "medium" for r in requests)
    req = next(r for r in requests if r.event_id == "txn_1c116df6")
    d = build_agent(tools, scorer).decide(req)
    assert d.source == "fallback" and "account context (last 1 h)" in d.unknowns
    # the three payments the thief made right after it are not visible
    seen = tools.get_user_history(req.card_id, req.score_time, req.ingest_seq, 24)
    assert {"txn_0b833001", "txn_f6166c72", "txn_e8d933f9"}.isdisjoint(h.event_id for h in seen)


def test_sample_keeps_the_fraud_share_and_is_repeatable():
    from agent.replay import sample_cases
    reqs = [request(pay=payment(eid=f"txn_{i:03d}", seq=i)) for i in range(100)]
    truth = {f"txn_{i:03d}": i % 5 == 0 for i in range(100)}          # 20% fraud
    a = sample_cases(reqs, truth, 25, seed=7)
    assert len(a) == 25 and sum(truth[r.event_id] for r in a) == 5
    assert [r.event_id for r in a] == sorted(r.event_id for r in a)    # arrival order kept
    assert a == sample_cases(reqs, truth, 25, seed=7)
    assert a != sample_cases(reqs, truth, 25, seed=8)

