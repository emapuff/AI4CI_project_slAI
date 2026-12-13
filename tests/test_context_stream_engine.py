"""T05 context stream running inside the real engine (simulator.engine)."""
from __future__ import annotations

from pathlib import Path

from simulator.context_stream import generate as context_generate
from simulator.engine import SimulationEngine
from simulator.profiles import load_yaml

REPO = Path(__file__).resolve().parents[1]
CONTEXT_KEYS = {
    "stream", "event_id", "event_time", "card_id", "user_id", "event_type",
    "vpn_proxy", "vpn_proxy_source", "new_device", "device_first_seen",
    "login_anomaly", "ingest_time", "ingest_seq",
}


def _engine(tmp_path: Path, seed: int = 11) -> SimulationEngine:
    cfg = load_yaml(REPO / "config" / "simulator.yaml")
    cfg["engine"].update(seed=seed, n_cardholders=300, duration_hours=60 / 3600)
    cfg["transactions"]["rate_multiplier"] = 300.0
    return SimulationEngine.from_config(
        cfg, context_generator=context_generate, output_dir=tmp_path
    )


def test_context_stream_runs_in_engine(tmp_path: Path) -> None:
    engine = _engine(tmp_path)
    engine.run()
    txns, ctx = engine._transactions_sink, engine._context_sink
    assert txns and ctx
    # roughly one context event per 5-20 transactions (account events fan out
    # to every linked card, so allow some headroom)
    assert 0.03 < len(ctx) / len(txns) < 0.4
    for ev in ctx:
        assert ev["stream"] == "user.context.events"
        assert set(ev) == CONTEXT_KEYS
        assert ev["event_time"].endswith("Z")
        assert not [k for k in ev if k.startswith("_")]


def test_context_events_reference_known_cards(tmp_path: Path) -> None:
    engine = _engine(tmp_path)
    engine.run()
    for ev in engine._context_sink:
        card = engine.cards[ev["card_id"]]
        assert card.user_id == ev["user_id"]


def test_context_stream_reproducible_with_same_seed(tmp_path: Path) -> None:
    a = _engine(tmp_path / "a")
    b = _engine(tmp_path / "b")
    a.run()
    b.run()
    assert a._context_sink == b._context_sink


def test_fraud_context_uses_truth_flag(tmp_path: Path) -> None:
    """Context for fraudulent transactions must use the fraud signal rates."""
    from simulator.engine import ScenarioHandler
    from simulator.transactions import make_transaction

    def all_fraud(rng, now, cardholders, cards, config):
        out = []
        for card in list(cards.values())[:40]:
            out.append(make_transaction(
                card, cardholders[card.user_id], now, rng,
                is_fraud=True, scenario="card_testing", attack_id="atk_t",
            ))
        return out

    cfg = load_yaml(REPO / "config" / "simulator.yaml")
    cfg["engine"].update(n_cardholders=200, duration_hours=60 / 3600)
    cfg["transactions"]["rate_multiplier"] = 0.0
    cfg["context_stream"]["events_per_txn"] = [1.0, 1.0]  # one per txn
    engine = SimulationEngine.from_config(
        cfg,
        scenarios={"card_testing": ScenarioHandler(generate=all_fraud)},
        context_generator=context_generate,
        output_dir=tmp_path,
    )
    engine.run()
    ctx = engine._context_sink
    assert len(ctx) > 1000
    login_rate = sum(e["login_anomaly"] for e in ctx) / len(ctx)
    # fraud rate 50.4%; legit rate would be 29.9%
    assert 0.45 < login_rate < 0.56, login_rate
