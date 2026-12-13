"""End-to-end Week 2 demo: simulate, add delayed labels, build the training table.

    python -m etl.demo --minutes 60 --cardholders 2000

Writes into ``out_week2/``: the engine's three files,
``labels.fraud_report.jsonl``, ``training.csv`` (trainable rows),
``training.snapshot.csv`` (all rows) and ``training.manifest.json``. The table
is built as of the end of the run plus the maturity window (30 days, the
longest report delay), so every report that will ever arrive has arrived; the
fraud still labelled legit is the fraud that was never reported.
"""

from __future__ import annotations

import argparse
from datetime import timedelta
from pathlib import Path

from etl.pipeline import DEFAULT_MATURITY_DAYS, run
from simulator.clock import format_utc_iso_ms
from simulator.context_stream import generate as context_generate
from simulator.engine import SimulationEngine
from simulator.labels import write_labels
from simulator.profiles import load_yaml
from simulator.scenarios import build_handlers

REPO = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--minutes", type=float, default=60.0)
    p.add_argument("--cardholders", type=int, default=2000)
    p.add_argument("--fraud-rate", type=float, default=0.01, help="raised from 0.001 so a short run has fraud")
    p.add_argument("--out", default="out_week2")
    args = p.parse_args(argv)

    cfg = load_yaml(REPO / "config" / "simulator.yaml")
    cfg["engine"].update(n_cardholders=args.cardholders, duration_hours=args.minutes / 60)
    cfg["fraud_scenarios"]["fraud_rate"] = args.fraud_rate
    engine = SimulationEngine.from_config(
        cfg,
        scenarios=build_handlers(cfg["fraud_scenarios"]),
        context_generator=context_generate,
        output_dir=REPO / args.out,
    )
    engine.run()
    write_labels(REPO / args.out, cfg)

    maturity = float((cfg.get("etl") or {}).get("label_maturity_days", DEFAULT_MATURITY_DAYS))
    as_of = format_utc_iso_ms(engine.clock.now + timedelta(days=maturity))
    print(run(REPO / args.out, as_of, REPO / args.out / "training.csv", maturity))


if __name__ == "__main__":
    main()
