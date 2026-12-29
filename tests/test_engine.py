from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np

from simulator.engine import ScenarioHandler, SimulationEngine
from simulator.models import TruthRecord
from simulator.transactions import make_transaction


def _base_config(duration_hours: float = 1 / 360) -> dict[str, Any]:
    return {
        "engine": {
            "seed": 42,
            "start_time": "2026-12-14T00:00:00Z",
            "duration_hours": duration_hours,
            "step_seconds": 1.0,
            "mode": "fast",
            "n_cardholders": 20,
            "alert_timeout_seconds": 5.0,
        },
        "transactions": {"rate_multiplier": 500.0, "late_fraction": 0.0},
        "fraud_scenarios": {"fraud_rate": 0.001},
        "context_stream": {},
    }


def test_engine_step_order_delay_and_truth_stripping(tmp_path: Path) -> None:
    observed_step_txns: list[int] = []
    blocked_calls: list[tuple[str, datetime]] = []

    def fake_fraud_gen(rng, now, cardholders, cards, config):
        if now.second != 0:
            return []
        card = next(iter(cards.values()))
        ch = cardholders[card.user_id]
        return [
            make_transaction(
                card,
                ch,
                now,
                rng,
                event_id="txn_fraud_delayed",
                is_fraud=True,
                scenario="card_testing",
                attack_id="atk_000099",
                _delay_seconds=2.0,  # emitted at step t+2
            )
        ]

    def fake_context_gen(rng, now, cardholders, cards, config, step_transactions):
        observed_step_txns.append(len(step_transactions))
        return [
            {
                "stream": "user.context.events",
                "event_id": f"ctx_{now.second}",
                "event_time": now,
                "card_id": next(iter(cards.keys())),
                "vpn_proxy": False,
            }
        ]

    engine = SimulationEngine.from_config(
        config=_base_config(duration_hours=3 / 3600),  # 3 steps: t=0, 1, 2
        scenarios={
            "card_testing": ScenarioHandler(
                generate=fake_fraud_gen,
                on_blocked=lambda atk_id, ts: blocked_calls.append((atk_id, ts)),
            )
        },
        context_generator=fake_context_gen,
        output_dir=tmp_path,
    )

    # Step 0 (t=00:00:00): fraud txn is delayed by 2s, so not emitted yet
    engine.step()
    assert observed_step_txns[0] >= 1
    assert all(
        r["event_id"] != "txn_fraud_delayed" for r in engine._transactions_sink
    )

    # Step 1 (t=00:00:01): still held back
    engine.step()
    assert all(
        r["event_id"] != "txn_fraud_delayed" for r in engine._transactions_sink
    )

    # Step 2 (t=00:00:02): delayed record arrives and internal fields are stripped
    engine.step()
    delayed_rows = [
        r
        for r in engine._transactions_sink
        if r["event_id"] == "txn_fraud_delayed"
    ]
    assert len(delayed_rows) == 1
    assert "_truth" not in delayed_rows[0]
    assert "_delay_seconds" not in delayed_rows[0]
    assert delayed_rows[0]["event_time"] == "2026-12-14T00:00:00.000Z"

    # Decision hook: ALERT_USER -> CANCEL triggers scenario.on_blocked
    engine.apply_decision("txn_fraud_delayed", "ALERT_USER")
    engine.apply_decision("txn_fraud_delayed", "CANCEL")
    assert len(blocked_calls) == 1
    assert blocked_calls[0][0] == "atk_000099"

    paths = engine.write_jsonl_sinks()
    assert paths["transactions"].exists()
    assert paths["context"].exists()
    assert paths["ground_truth"].exists()


def test_engine_alert_timeout_marks_uncertain(tmp_path: Path) -> None:
  cfg = _base_config(duration_hours=10 / 3600)
  cfg["transactions"]["rate_multiplier"] = 50000.0

  engine = SimulationEngine.from_config(
      config=cfg,
      output_dir=tmp_path,
  )
  engine.step()
  assert engine._transactions_sink, "Expected at least one transaction on step 0"
  first_txn_id = engine._transactions_sink[0]["event_id"]

  engine.apply_decision(first_txn_id, "ALERT_USER")

  # Advance 6 steps (> 5.0s alert_timeout_seconds)
  for _ in range(6):
    engine.step()

  alert = engine._pending_alerts[first_txn_id]
  assert alert.outcome == "uncertain"
  assert alert.resolved_at == alert.expires_at
  assert alert.resolved_by == "alert_timeout"
  engine.finalize_alerts()
  paths = engine.write_jsonl_sinks()
  label = json.loads(paths["alert_labels"].read_text("utf-8").strip())
  assert (label["label"], label["label_source"]) == ("uncertain", "alert_timeout")


def test_timeout_opens_a_ticket_only_for_a_legitimate_payment(tmp_path: Path) -> None:
    engine = SimulationEngine.from_config(config=_base_config(), output_dir=tmp_path)
    card = next(iter(engine.cards.values()))
    for event_id, is_fraud in (("legit", False), ("fraud", True)):
        engine._truth_by_event_id[event_id] = TruthRecord(event_id=event_id, card_id=card.card_id, is_fraud=is_fraud)
        engine.apply_decision(event_id, "ALERT_USER", now=engine.clock.now)
    engine.finalize_alerts()
    engine.finalize_alerts()
    assert {alert.outcome for alert in engine.resolved_alerts()} == {"uncertain"}
    assert [(t["event_id"], t["reason"], t["penalty_eur"]) for t in engine._support_tickets] == [
        ("legit", "alert_timeout", 25.0)
    ]


def test_wrong_cancel_ticket_is_written_to_files(tmp_path: Path) -> None:
    cfg = _base_config(duration_hours=10 / 3600)
    cfg["transactions"]["rate_multiplier"] = 50000.0
    engine = SimulationEngine.from_config(config=cfg, output_dir=tmp_path)
    engine.step()
    event_id = engine._transactions_sink[0]["event_id"]
    alert_at = engine.clock.now

    engine.apply_decision(event_id, "ALERT_USER", now=alert_at)
    engine.apply_decision(event_id, "CANCEL", responder="user_reply", now=alert_at + timedelta(seconds=1))
    alert = engine._pending_alerts[event_id]
    assert alert.outcome == "cancelled"
    assert len(engine._support_tickets) == 1
    assert engine._support_tickets[0]["penalty_eur"] == 25.0

    paths = engine.write_jsonl_sinks()
    alert_row = json.loads(paths["alert_outcomes"].read_text("utf-8").strip())
    ticket_row = json.loads(paths["support_tickets"].read_text("utf-8").strip())
    label_row = json.loads(paths["alert_labels"].read_text("utf-8").strip())
    assert alert_row["outcome"] == "cancelled"
    assert ticket_row["event_id"] == event_id
    assert (label_row["label"], label_row["label_source"]) == ("fraud", "alert_reply")


def test_cancel_at_timeout_is_too_late_and_the_timeout_cancels(tmp_path: Path) -> None:
    engine = SimulationEngine.from_config(config=_base_config(), output_dir=tmp_path)
    card = next(iter(engine.cards.values()))
    event_id = "fraud_after_timeout"
    engine._truth_by_event_id[event_id] = TruthRecord(
        event_id=event_id, card_id=card.card_id, is_fraud=True,
        scenario="card_testing", attack_id="attack_1",
    )
    blocked = []
    engine.scenarios["card_testing"] = ScenarioHandler(
        generate=lambda *args: [], on_blocked=lambda attack_id, at: blocked.append((attack_id, at))
    )
    alert_at = engine.clock.now
    engine.apply_decision(event_id, "ALERT_USER", now=alert_at)
    alert = engine._pending_alerts[event_id]

    result = engine.apply_decision(
        event_id, "CANCEL", responder="user_reply", now=alert.expires_at
    )

    assert result["status"] == "alert_timed_out"
    assert alert.outcome == "uncertain"
    assert blocked == [("attack_1", alert.expires_at)]  # once, by the timeout

def test_engine_reproducible_with_same_seed(tmp_path: Path) -> None:
    cfg = _base_config(duration_hours=5 / 3600)
    e1 = SimulationEngine.from_config(config=cfg, output_dir=tmp_path / "run1")
    e2 = SimulationEngine.from_config(config=cfg, output_dir=tmp_path / "run2")

    e1.run()
    e2.run()

    assert e1._transactions_sink == e2._transactions_sink
    assert e1._truth_sink == e2._truth_sink