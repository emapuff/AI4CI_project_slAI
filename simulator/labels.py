"""Delayed labels: when does the bank learn that a transaction was fraud?

The engine knows the truth at once (``ground_truth.jsonl``), but the real
system only learns it later. This module turns the ground truth into label
events with a ``label_time``, the moment the label became known
(``docs/WEEK2_CONTRACTS.md`` section 3).

Week 2 produces one label source:

- ``fraud_report``: the cardholder reports the fraud days to weeks later. One
  report covers a whole attack, so every transaction of the attack gets the
  same ``label_time``. Some attacks are never reported.

Week 4 adds ``alert_reply`` (the user confirms or answers "not me") and
``alert_timeout`` (no reply, label "uncertain"). They use the same record
layout, so the ETL does not change when they arrive.

Legitimate transactions get no label record. The ETL treats a transaction as
legitimate once it is older than the maturity window with no fraud report.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from simulator.clock import format_utc_iso_ms, parse_utc_iso

# One file per label producer, so rerunning this never erases the Week 4
# alert labels (the ETL reads every labels*.jsonl).
LABELS_FILE = "labels.fraud_report.jsonl"

# Distinct from the engine's child streams (spawn keys 0..n), so adding labels
# never changes the random numbers of the simulation itself.
_LABELS_SPAWN_KEY = (1000,)

DEFAULTS: dict[str, Any] = {
    "fraud_report_prob": 0.85,
    "report_delay_hours": {"median": 72.0, "sigma": 1.0, "min": 1.0, "max": 1080.0},
}


def labels_rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(
        np.random.SeedSequence(seed, spawn_key=_LABELS_SPAWN_KEY)
    )


def _report_delay(rng: np.random.Generator, cfg: dict[str, Any]) -> timedelta:
    d = {**DEFAULTS["report_delay_hours"], **(cfg.get("report_delay_hours") or {})}
    hours = float(rng.lognormal(np.log(float(d["median"])), float(d["sigma"])))
    hours = min(max(hours, float(d["min"])), float(d["max"]))
    return timedelta(hours=hours)


def generate_delayed_labels(
    transactions: list[dict[str, Any]],
    ground_truth: list[dict[str, Any]],
    config: dict[str, Any] | None,
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    """Fraud-report labels for the fraudulent transactions in ``ground_truth``.

    ``transactions`` supplies each event's ``event_time``. Fraud events that
    never reached the transaction stream are skipped.
    """
    cfg = {**DEFAULTS, **(config or {})}
    report_prob = float(cfg["fraud_report_prob"])
    event_time = {t["event_id"]: parse_utc_iso(t["event_time"]) for t in transactions}

    # group fraud events by attack: one report per attack
    groups: dict[str, list[dict[str, Any]]] = {}
    for truth in ground_truth:
        if not truth.get("is_fraud") or truth["event_id"] not in event_time:
            continue
        key = truth.get("attack_id") or truth["event_id"]
        groups.setdefault(key, []).append(truth)

    labels: list[dict[str, Any]] = []
    for key in sorted(groups):  # sorted -> reproducible
        members = groups[key]
        if rng.random() >= report_prob:
            continue  # this attack is never reported
        first_seen: datetime = min(event_time[m["event_id"]] for m in members)
        last_seen: datetime = max(event_time[m["event_id"]] for m in members)
        # the report comes after the last payment, but never later than "max"
        # after the first one, so every payment is labelled within the window
        max_h = float({**DEFAULTS["report_delay_hours"], **(cfg.get("report_delay_hours") or {})}["max"])
        latest = first_seen + timedelta(hours=max_h)
        label_time = format_utc_iso_ms(max(min(last_seen + _report_delay(rng, cfg), latest), last_seen))
        for m in sorted(members, key=lambda m: m["event_id"]):
            labels.append({
                "label_id": "lbl_" + rng.bytes(5).hex(),
                "event_id": m["event_id"],
                "card_id": m["card_id"],
                "label": "fraud",
                "label_source": "fraud_report",
                "label_time": label_time,
            })
    labels.sort(key=lambda r: (r["label_time"], r["event_id"]))
    return labels


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_labels(output_dir: str | Path, config: dict[str, Any]) -> Path:
    """Read the engine's output files and write ``labels.jsonl`` next to them."""
    out = Path(output_dir)
    seed = int((config.get("engine") or {}).get("seed", 42))
    labels = generate_delayed_labels(
        _read_jsonl(out / "transactions.raw.jsonl"),
        _read_jsonl(out / "ground_truth.jsonl"),
        config.get("labels"),
        labels_rng(seed),
    )
    path = out / LABELS_FILE
    with path.open("w", encoding="utf-8") as f:
        for row in labels:
            f.write(json.dumps(row) + "\n")
    return path


def main(argv: list[str] | None = None) -> None:
    import argparse

    from simulator.profiles import load_yaml

    p = argparse.ArgumentParser(description="Write labels.jsonl from an engine run")
    p.add_argument("--input", default="out", help="directory with the engine's output files")
    p.add_argument("--config", default="config/simulator.yaml")
    args = p.parse_args(argv)
    print(write_labels(args.input, load_yaml(args.config)))


if __name__ == "__main__":
    main()
