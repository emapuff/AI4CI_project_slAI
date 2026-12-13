"""Offline ETL (Week 2): stored history -> leakage-free training table.

    extract    load transactions, context events and labels (etl.loader)
    transform  replay the history in arrival order through the shared
               FeatureBuilder, so every row sees only what had arrived when
               the transaction was scored (etl.features)
    join       add the label known at ``as_of`` (etl.labels)
    load       write the table (.csv, .jsonl or .parquet)

Run::

    python -m etl.pipeline --input out --as-of 2027-01-15T00:00:00Z --output out/training.csv

``as_of`` is the moment the dataset is built "as if": records that arrived
after it and labels that became known after it are not used.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

from etl.features import CTX_STREAM, TXN_STREAM, FeatureBuilder
from etl.labels import resolve_labels
from etl.loader import dedupe, load_table, write_table
from simulator.clock import parse_utc_iso

DEFAULT_MATURITY_DAYS = 30.0


def build_features(
    transactions: list[dict[str, Any]],
    context_events: list[dict[str, Any]],
    as_of: datetime | None = None,
) -> list[dict[str, Any]]:
    """One feature row per transaction that arrived by ``as_of``."""
    records = []
    for r in dedupe(transactions):
        records.append({**r, "stream": TXN_STREAM})
    for r in dedupe(context_events):
        records.append({**r, "stream": CTX_STREAM})
    if as_of is not None:
        records = [r for r in records if parse_utc_iso(r["ingest_time"]) <= as_of]

    batches: dict[datetime, list[dict[str, Any]]] = {}
    for r in records:
        batches.setdefault(parse_utc_iso(r["ingest_time"]), []).append(r)

    builder = FeatureBuilder()
    rows: list[dict[str, Any]] = []
    for arrival in sorted(batches):
        batch = sorted(batches[arrival], key=lambda r: r["event_id"])  # deterministic
        rows.extend(builder.process_batch(batch, arrival))
    return rows


def build_training_table(
    transactions: list[dict[str, Any]],
    context_events: list[dict[str, Any]],
    labels: list[dict[str, Any]],
    as_of: datetime,
    maturity_days: float = DEFAULT_MATURITY_DAYS,
) -> list[dict[str, Any]]:
    rows = build_features(transactions, context_events, as_of)
    return resolve_labels(rows, labels, as_of, maturity_days)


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
    path = write_table(table, output)
    return {"rows": len(table), "labels": dict(Counter(r["label"] for r in table)), "path": str(path)}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Leakage-free offline ETL")
    p.add_argument("--input", default="out", help="directory with the simulator output")
    p.add_argument("--as-of", required=True, help="build the dataset as of this UTC time, e.g. 2027-01-15T00:00:00Z")
    p.add_argument("--output", default="out/training.csv", help=".csv, .jsonl or .parquet")
    p.add_argument("--maturity-days", type=float, default=DEFAULT_MATURITY_DAYS,
                   help="days without a fraud report after which a transaction counts as legit")
    args = p.parse_args(argv)
    print(run(args.input, args.as_of, args.output, args.maturity_days))


if __name__ == "__main__":
    main()
