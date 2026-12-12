"""Tests for the engine fixes needed by T03 (fraud scenarios) and T05 (context stream)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from simulator.engine import ScenarioHandler, SimulationEngine
from simulator.models import Cardholder
from simulator.profiles import load_yaml
from simulator.transactions import make_transaction

REPO = Path(__file__).resolve().parents[1]


def _config() -> dict[str, Any]:
    return {
        "engine": {
            "seed": 7,
            "start_time": "2026-12-14T00:00:00Z",
            "duration_hours": 5 / 3600,
            "step_seconds": 1.0,
            "mode": "fast",
            "n_cardholders": 20,
        },
        "transactions": {"rate_multiplier": 500.0, "late_fraction": 0.0},
        "fraud_scenarios": {"fraud_rate": 0.001},
        "context_stream": {},
    }


def test_calibration_paths_in_config_exist() -> None:
    cfg = load_yaml(REPO / "config" / "simulator.yaml")
    for path in cfg["engine"]["calibration"].values():
        assert (REPO / path).exists(), f"calibration file missing: {path}"


def test_cardholder_has_account_takeover_fields() -> None:
    ch = Cardholder(
        user_id="u", home_country="RO", home_city="Iasi",
        usual_device_hash="d", usual_ip_country="RO",
    )
    assert ch.current_device_hash is None
    assert ch.current_ip_country is None
    assert ch.shipping_address is None


def test_internal_underscore_fields_never_reach_streams(tmp_path: Path) -> None:
    def fraud_gen(rng, now, cardholders, cards, config):
        card = next(iter(cards.values()))
        rec = make_transaction(card, cardholders[card.user_id], now, rng,
                               is_fraud=True, scenario="card_testing",
                               attack_id="atk_1")
        rec["_declined"] = True
        rec["_scenario_emits_context"] = True
        return [rec]

    def ctx_gen(rng, now, cardholders, cards, config, step_transactions):
        return [{"stream": "user.context.events", "event_id": "ctx_x",
                 "event_time": now, "card_id": "c", "user_id": "u",
                 "_internal": 1}]

    engine = SimulationEngine.from_config(
        _config(),
        scenarios={"card_testing": ScenarioHandler(generate=fraud_gen)},
        context_generator=ctx_gen,
        output_dir=tmp_path,
    )
    engine.run()
    for rec in engine._transactions_sink + engine._context_sink:
        assert not [k for k in rec if k.startswith("_")], rec


def test_scenario_can_receive_step_transactions(tmp_path: Path) -> None:
    seen: list[int] = []

    def wants(rng, now, cardholders, cards, config, step_transactions):
        seen.append(len(step_transactions))
        return []

    def five_args(rng, now, cardholders, cards, config):
        return []

    engine = SimulationEngine.from_config(
        _config(),
        scenarios={
            "card_testing": ScenarioHandler(generate=wants,
                                            wants_step_transactions=True),
            "cash_out": ScenarioHandler(generate=five_args),
        },
        output_dir=tmp_path,
    )
    engine.run()
    assert len(seen) == 5
    assert sum(seen) == len(engine._transactions_sink)
