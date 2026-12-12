"""Tests for the three fraud scenarios (T03)."""

from __future__ import annotations

from collections import Counter
from datetime import timedelta
from pathlib import Path

import pytest

from simulator.context_stream import generate as context_generate
from simulator.engine import SimulationEngine
from simulator.profiles import load_yaml
from simulator.scenarios import (
    AccountTakeoverScenario,
    CardTestingScenario,
    CashOutScenario,
    ScenarioRunner,
    build_handlers,
)

from conftest import rng, small_population, utc

REPO = Path(__file__).resolve().parents[1]
SCENARIOS = {"card_testing", "cash_out", "account_takeover"}


def _run_attack(scenario, r, cardholders, cards, card=None, max_steps=50):
    """Start one attack and step it to completion; return all records."""
    if card is None:
        card = next(iter(cards.values()))
    ch = cardholders[card.user_id]
    attack = scenario.start(r, utc(), card, ch, cards)
    records = []
    steps = 0
    while not attack.finished and steps < max_steps:
        records.extend(scenario.step(r, utc() + timedelta(seconds=steps), attack, card, ch, cards))
        steps += 1
    return attack, records


def _txns(records):
    return [r for r in records if r["stream"] == "transactions.raw"]


# -- single scenarios -------------------------------------------------------

def test_card_testing_many_small_charges():
    cardholders, cards = small_population()
    attack, recs = _run_attack(CardTestingScenario(), rng(1), cardholders, cards)
    txns = _txns(recs)
    assert len(txns) >= 8
    small = [t for t in txns if t["amount"] <= 5.0]
    assert len(small) >= 8
    assert all(t["_truth"]["is_fraud"] for t in txns)
    assert all(t["_truth"]["scenario"] == "card_testing" for t in txns)
    assert all(t["_truth"]["attack_id"] == attack.attack_id for t in txns)
    assert all(t["channel"] == "W" for t in txns)
    assert attack.finished
    assert cards[attack.card_id].compromised_by is None  # card released


def test_cash_out_high_value_short_burst():
    cardholders, cards = small_population()
    _, recs = _run_attack(CashOutScenario(), rng(2), cardholders, cards)
    txns = _txns(recs)
    assert 2 <= len(txns) <= 6
    assert all(t["amount"] >= 400.0 for t in txns)
    assert all(t["_truth"]["scenario"] == "cash_out" for t in txns)
    assert all(t["channel"] in {"C", "W", "H"} for t in txns)


def test_account_takeover_emits_context_then_txns():
    cardholders, cards = small_population()
    card = next(iter(cards.values()))
    ch = cardholders[card.user_id]
    attack, recs = _run_attack(AccountTakeoverScenario(), rng(3), cardholders, cards, card=card)

    ctx = [r for r in recs if r["stream"] == "user.context.events"]
    txns = _txns(recs)
    assert ctx, "takeover must emit context events first"
    assert recs.index(ctx[0]) < recs.index(txns[0])
    assert all(e["login_anomaly"] and e["new_device"] and e["vpn_proxy"] for e in ctx)
    # transactions come from the new device in a foreign country
    assert {t["device_hash"] for t in txns} == {attack.state["new_device_hash"]}
    assert all(t["ip_country"] != ch.home_country for t in txns)
    assert all(t["_scenario_emits_context"] for t in txns)


def test_account_takeover_restores_account_state():
    cardholders, cards = small_population()
    card = next(iter(cards.values()))
    ch = cardholders[card.user_id]
    before = (ch.current_device_hash, ch.current_ip_country, ch.shipping_address)
    sc = AccountTakeoverScenario()
    attack = sc.start(rng(3), utc(), card, ch, cards)
    # while the attack runs, the account looks taken over
    assert ch.current_device_hash == attack.state["new_device_hash"]
    assert ch.current_ip_country == attack.state["attacker_country"]
    assert card.compromised_by == attack.attack_id
    sc.end_attack(attack, card, ch)
    assert (ch.current_device_hash, ch.current_ip_country, ch.shipping_address) == before
    assert card.compromised_by is None


def test_account_takeover_context_per_linked_card():
    cardholders, cards = small_population()
    ch = next(c for c in cardholders.values() if len(c.card_ids) == 2)
    card = cards[ch.card_ids[0]]
    _, recs = _run_attack(AccountTakeoverScenario(), rng(4), cardholders, cards, card=card)
    ctx = [r for r in recs if r["stream"] == "user.context.events"]
    assert {e["card_id"] for e in ctx} >= set(ch.card_ids)


def test_on_blocked_stops_attack():
    cardholders, cards = small_population()
    sc = CashOutScenario()
    card = next(iter(cards.values()))
    attack = sc.start(rng(5), utc(), card, cardholders[card.user_id], cards)
    sc.on_blocked(attack, utc())
    assert attack.blocked and attack.finished


# -- runner -----------------------------------------------------------------

def test_runner_start_probability_follows_fraud_rate_and_mix():
    runner = ScenarioRunner(CashOutScenario(), mean_attack_txns=5.0)
    cfg = {"fraud_rate": 0.01, "mix": {"card_testing": 0.5, "cash_out": 0.5}}
    # 1000 normal txns * 1% = 10 fraud txns = 2 attacks of 5; cash-out gets half
    assert abs(runner._start_probability(cfg, 1000) - 1.0) < 1e-9
    assert abs(runner._start_probability(cfg, 100) - 0.1) < 1e-9
    off = ScenarioRunner(AccountTakeoverScenario(), mean_attack_txns=5.0)
    assert off._start_probability(cfg, 1000) == 0.0  # not in the mix


def test_build_handlers_one_per_enabled_scenario():
    handlers = build_handlers({"cash_out": {"enabled": False}})
    assert set(handlers) == {"card_testing", "account_takeover"}
    assert all(h.wants_step_transactions and h.on_blocked for h in handlers.values())


# -- inside the real engine -------------------------------------------------

def _engine(tmp_path, seed=5, n=800, seconds=3600, fraud_rate=0.08):
    cfg = load_yaml(REPO / "config" / "simulator.yaml")
    cfg["engine"].update(seed=seed, n_cardholders=n, duration_hours=seconds / 3600)
    cfg["transactions"]["rate_multiplier"] = 60.0
    cfg["fraud_scenarios"]["fraud_rate"] = fraud_rate
    return SimulationEngine.from_config(
        cfg,
        scenarios=build_handlers(cfg["fraud_scenarios"]),
        context_generator=context_generate,
        output_dir=tmp_path,
    )


@pytest.fixture(scope="module")
def big_run(tmp_path_factory):
    """One shared engine run (n=800, 1 h, fraud_rate 8%) for the read-only tests."""
    engine = _engine(tmp_path_factory.mktemp("big"))
    engine.run()
    return engine


def test_all_three_scenarios_run_in_engine(big_run):
    engine = big_run
    fraud = [t for t in engine._truth_sink if t["is_fraud"]]
    assert {t["scenario"] for t in fraud} == SCENARIOS
    assert all(t["attack_id"] for t in fraud)
    # every written transaction has a ground-truth row (a late record can
    # still be waiting in the engine's delay queue when the run ends)
    truth_ids = {t["event_id"] for t in engine._truth_sink}
    assert {t["event_id"] for t in engine._transactions_sink} <= truth_ids
    # no internal fields leak into the streams
    for rec in engine._transactions_sink + engine._context_sink:
        assert not [k for k in rec if k.startswith("_")], rec


def test_fraud_share_is_near_fraud_rate(big_run):
    engine = big_run
    n_fraud = sum(t["is_fraud"] for t in engine._truth_sink)
    share = n_fraud / len(engine._truth_sink)
    # attacks come in bursts and some are still running at the end: allow wide band
    assert 0.04 < share < 0.14, share  # target 0.08


def test_scenario_mix_is_respected(big_run):
    engine = big_run
    attacks = {}
    for t in engine._truth_sink:
        if t["is_fraud"]:
            attacks[t["attack_id"]] = t["scenario"]
    counts = Counter(attacks.values())
    total = sum(counts.values())
    assert total > 30
    # config mix is the share of attacks: 0.4 / 0.3 / 0.3
    assert 0.2 < counts["card_testing"] / total < 0.6
    assert counts["cash_out"] > 0 and counts["account_takeover"] > 0


def test_takeover_context_reaches_context_stream(big_run):
    engine = big_run
    takeover_users = {
        engine.cards[t["card_id"]].user_id
        for t in engine._truth_sink
        if t["scenario"] == "account_takeover"
    }
    assert takeover_users
    forced = [
        e for e in engine._context_sink
        if e["user_id"] in takeover_users
        and e["login_anomaly"] and e["new_device"] and e["vpn_proxy"]
    ]
    assert forced


def test_cancel_reaches_the_right_attacker(tmp_path):
    engine = _engine(tmp_path, n=800, seconds=600, fraud_rate=0.05)
    runners = {}
    for name, handler in engine.scenarios.items():
        runners[name] = handler.on_blocked.__self__
    # step until a long-running card-testing attack has started
    attack_id = None
    for _ in range(600):
        engine.step()
        active = runners["card_testing"].active
        if active:
            attack_id = next(iter(active))
            break
    assert attack_id, "expected a card testing attack to start"
    txn = next(
        t for t in engine._truth_sink
        if t["attack_id"] == attack_id and t["is_fraud"]
    )
    result = engine.apply_decision(txn["event_id"], "CANCEL")
    assert result["status"] == "cancelled"
    assert attack_id not in runners["card_testing"].active
    card = engine.cards[txn["card_id"]]
    assert card.compromised_by is None or card.compromised_by != attack_id


def test_engine_run_reproducible_from_seed(tmp_path):
    a = _engine(tmp_path / "a", seed=9, n=200, seconds=600, fraud_rate=0.05)
    b = _engine(tmp_path / "b", seed=9, n=200, seconds=600, fraud_rate=0.05)
    a.run()
    b.run()
    assert a._transactions_sink == b._transactions_sink
    assert a._context_sink == b._context_sink
    assert a._truth_sink == b._truth_sink
    c = _engine(tmp_path / "c", seed=10, n=200, seconds=600, fraud_rate=0.05)
    c.run()
    assert c._transactions_sink != a._transactions_sink
