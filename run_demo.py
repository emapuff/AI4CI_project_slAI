from datetime import datetime, timezone
from pathlib import Path
import json

from simulator.engine import ScenarioHandler, SimulationEngine
from simulator.profiles import load_yaml
from simulator.transactions import make_transaction


def demo_fraud_scenario(rng, now, cardholders, cards, config):
  # Trigger one sample delayed fraud event on the 3rd second (t = 2s)
  if now.second != 2 or not cards:
    return []
  first_card = next(iter(cards.values()))
  owner = cardholders[first_card.user_id]
  return [
      make_transaction(
          card=first_card,
          cardholder=owner,
          now=now,
          rng=rng,
          amount=1.50,
          is_fraud=True,
          scenario="card_testing",
          attack_id="atk_demo_001",
          _delay_seconds=2.0,  # Arrives at t = 4s
      )
  ]


def demo_context_stream(rng, now, cardholders, cards, config, step_transactions):
  events = []
  for txn in step_transactions:
    if rng.random() < 0.25:
      events.append({
          "stream": "user.context.events",
          "event_id": f"ctx_{txn['event_id']}",
          "event_time": now,
          "user_id": txn["user_id"],
          "card_id": txn["card_id"],
          "vpn_proxy": bool(rng.random() < 0.10),
          "new_device": False,
          "login_anomaly": False,
      })
  return events


def main() -> None:
  cfg = load_yaml("config/simulator.yaml")
  cfg["engine"]["n_cardholders"] = 100
  cfg["engine"]["duration_hours"] = 10 / 3600  # 10 steps (10 seconds)
  cfg["transactions"]["rate_multiplier"] = 200.0

  blocked_attacks: list[tuple[str, datetime]] = []

  engine = SimulationEngine.from_config(
      config=cfg,
      scenarios={
          "card_testing": ScenarioHandler(
              generate=demo_fraud_scenario,
              on_blocked=lambda atk_id, ts: blocked_attacks.append((atk_id, ts)),
          )
      },
      context_generator=demo_context_stream,
      output_dir=Path("out_demo"),
  )

  for step_idx in range(10):
    stats = engine.step()
    print(f"Step {step_idx} ({engine.clock.now.isoformat()}): {stats}")

  # Test decision hook on the first transaction if one was emitted
  if engine._transactions_sink:
    sample_txn_id = engine._transactions_sink[0]["event_id"]
    print("Decision test:", engine.apply_decision(sample_txn_id, "ALERT_USER"))
    print("Cancel test:  ", engine.apply_decision(sample_txn_id, "CANCEL"))

  paths = engine.write_jsonl_sinks()
  print("\nWrote files:")
  for name, path in paths.items():
    lines = path.read_text(encoding="utf-8").splitlines()
    print(f"  - {name}: {path} ({len(lines)} lines)")
    if lines:
      print("    sample:", json.loads(lines[0]))


if __name__ == "__main__":
  main()