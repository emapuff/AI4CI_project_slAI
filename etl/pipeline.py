"""Offline ETL (Week 2): stored history -> leakage-free training table.

    extract    load transactions, context events and labels (etl.loader)
    transform  replay the history in arrival order through the shared
               FeatureBuilder, so every row sees only what had arrived
               before the transaction was scored (etl.features)
    join       add the label known at ``as_of`` (etl.labels)
    load       write three files:
                 <output>                 trainable rows only (fraud / legit)
                 <stem>.snapshot<suffix>  every row, incl. pending / uncertain
                 <stem>.manifest.json     as_of, maturity, feature version, counts

Run::

    python -m etl.pipeline --input out --as-of 2027-02-15T00:00:00Z --output out/training.csv

``as_of`` is the moment the dataset is built "as if": records that arrived
after it and labels that became known after it are not used.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

from etl.features import CTX_STREAM, FEATURE_NAMES, FEATURE_VERSION, TXN_STREAM, FeatureBuilder
from etl.labels import TRAINABLE, resolve_labels
from etl.loader import dedupe, load_table, write_table
from simulator.clock import format_utc_iso_ms, parse_utc_iso

# Must be >= the longest fraud-report delay (config labels.report_delay_hours.max
# = 720 h = 30 days), otherwise a reported fraud is first exported as legit.
DEFAULT_MATURITY_DAYS = 30.0


def build_features(
    transactions: list[dict[str, Any]],
    context_events: list[dict[str, Any]],
    as_of: datetime | None = None,
) -> list[dict[str, Any]]:
    """One feature row per transaction that arrived by ``as_of``."""
    records = [{**r, "stream": TXN_STREAM} for r in dedupe(transactions)]
    records += [{**r, "stream": CTX_STREAM} for r in dedupe(context_events)]
    if as_of is not None:
        records = [r for r in records if parse_utc_iso(r["ingest_time"]) <= as_of]
    return FeatureBuilder().process_batch(records)  # sorts by arrival_key


def build_training_table(
    transactions: list[dict[str, Any]],
    context_events: list[dict[str, Any]],
    labels: list[dict[str, Any]],
    as_of: datetime,
    maturity_days: float = DEFAULT_MATURITY_DAYS,
) -> list[dict[str, Any]]:
    """All rows with their point-in-time label (trainable or not)."""
    rows = build_features(transactions, context_events, as_of)
    return resolve_labels(rows, labels, as_of, maturity_days)


def trainable(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [r for r in rows if r["label"] in TRAINABLE]


def run(
    input_dir: str | Path,
    as_of: str | datetime,
    output: str | Path,
    maturity_days: float = DEFAULT_MATURITY_DAYS,
) -> dict[str, Any]:
    cutoff = parse_utc_iso(as_of)
    table = build_training_table(
        load_table("transactions", input_dir),
        load_table("context_events", input_dir),
        load_table("labels", input_dir),
        cutoff,
        maturity_days,
    )
    out = Path(output)
    train = trainable(table)
    write_table(train, out)
    snapshot = write_table(table, out.with_name(f"{out.stem}.snapshot{out.suffix}"))
    summary = {
        "as_of": format_utc_iso_ms(cutoff),
        "maturity_days": maturity_days,
        "feature_version": FEATURE_VERSION,
        "features": FEATURE_NAMES,
        "input": str(input_dir),
        "rows_total": len(table),
        "rows_trainable": len(train),
        "labels": dict(Counter(r["label"] for r in table)),
        "label_sources": dict(Counter(str(r["label_source"]) for r in table)),
        "training_file": Path(out).as_posix(),
        "snapshot_file": Path(snapshot).as_posix(),
    }
    manifest = out.with_name(f"{out.stem}.manifest.json")
    manifest.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return {k: summary[k] for k in ("rows_total", "rows_trainable", "labels", "training_file")}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Leakage-free offline ETL")
    p.add_argument("--input", default="out", help="directory with the simulator output")
    p.add_argument("--as-of", required=True, help="build the dataset as of this UTC time, e.g. 2027-02-15T00:00:00Z")
    p.add_argument("--output", default="out/training.csv", help=".csv, .jsonl or .parquet")
    p.add_argument("--maturity-days", type=float, default=DEFAULT_MATURITY_DAYS,
                   help="days without a fraud report after which a transaction counts as legit "
                        "(keep it >= the longest report delay)")
    args = p.parse_args(argv)
    print(run(args.input, args.as_of, args.output, args.maturity_days))


if __name__ == "__main__":
    main()
