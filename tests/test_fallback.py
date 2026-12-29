"""T23: the deterministic fallback rule and its comparison with alternatives."""
from __future__ import annotations

import pytest

from agent.compare_fallback import POLICIES, Case, evaluate
from agent.fallback import cost_rule
from agent.loop import Agent
from agent.tools import LocalTools
from tests.test_agent import payment, request

COSTS = {"alert_eur": 1.0, "wrong_cancel_eur": 25.0, "legit_miss_alert_prob": 0.10}


def test_alerts_only_above_the_break_even_amount():
    # score 2: 0.02 x amount against 1 + 0.98 x 0.1 x 25 = 3.45, so EUR 172.50
    assert cost_rule(request(score=2.0, pay=payment(amount=172.0)), COSTS)[0] == "ALLOW"
    assert cost_rule(request(score=2.0, pay=payment(amount=173.0)), COSTS)[0] == "ALERT_USER"


def test_a_tie_is_allowed():
    costs = {"alert_eur": 5.0, "wrong_cancel_eur": 0.0, "legit_miss_alert_prob": 0.0}
    assert cost_rule(request(score=50.0, pay=payment(amount=10.0)), costs)[0] == "ALLOW"
    assert cost_rule(request(score=50.0, pay=payment(amount=10.01)), costs)[0] == "ALERT_USER"


def test_the_configured_costs_decide():
    req = request(score=2.0, pay=payment(amount=173.0))
    assert cost_rule(req)[0] == "ALERT_USER"
    assert cost_rule(req, {"alert_eur": 2.0})[0] == "ALLOW"  # the other two keep their defaults


@pytest.mark.parametrize("amount", [None, "", "abc", float("nan"), float("inf"), 0, -5.0])
def test_an_unknown_amount_is_not_a_zero_amount(amount):
    action, reason = cost_rule(request(score=0.5, pay=payment(amount=amount)), COSTS)
    assert action == "ALERT_USER" and "unknown" in reason


def test_same_request_same_decision_and_the_agent_uses_the_rule():
    req = request(score=2.0)
    assert len({cost_rule(req, COSTS) for _ in range(5)}) == 1
    decision = Agent(None, LocalTools([], []), costs=COSTS).decide(req)
    assert decision.source == "fallback"
    assert decision.action == cost_rule(req, COSTS)[0] and decision.reason.startswith(cost_rule(req, COSTS)[1])


def test_comparison_costs_by_hand():
    medium = request(score=1.0, pay=payment(amount=3.0), txn_count_10m=2)
    cases = [
        Case("low", 100.0, "a", None),       # missed by the router, in both
        Case("medium", 3.0, "a", medium),
        Case("low", 40.0, "a", None),        # stopped by a fast answer to the payment before it
        Case("high", 10.0, None, None),      # legit alert: 1 + 0.1 x 25 = 3.50
        Case("low", 10.0, None, None),
    ]
    rule = evaluate(cases, POLICIES["cost rule"], COSTS, 0.5)
    assert (rule["fraud_alerted"], rule["fraud_medium"], rule["legit_medium"]) == (0, 1, 0)
    legit = 500 * 3.5 / 2
    assert rule["slow"] == rule["fast"] == pytest.approx(500 * 143 / 3 + legit)
    bursts = evaluate(cases, POLICIES["cost rule + bursts"], COSTS, 0.5)
    assert bursts["fraud_alerted"] == 1
    assert bursts["slow"] == pytest.approx(500 * 141 / 3 + legit)
    assert bursts["fast"] == pytest.approx(500 * 101 / 3 + legit)


def test_comparison_needs_fraud_and_legit():
    with pytest.raises(ValueError):
        evaluate([Case("low", 1.0, None, None)], POLICIES["allow all"], COSTS, 0.001)
