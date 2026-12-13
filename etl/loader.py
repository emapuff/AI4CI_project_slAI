"""Read and write the ETL's tables. The only file that knows about storage.

Today the tables come from the simulator's JSONL files. When Ema's storage
exists (PostgreSQL and/or Parquet, ``docs/WEEK2_CONTRACTS.md`` section 6),
only :func:`load_table` changes; the rest of the ETL stays the same.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

# logical table name -> simulator output file
JSONL_FILES = {
    "transactions": "transactions.raw.jsonl",
    "context_events": "user.context.events.jsonl",
    "labels": "labels.jsonl",
    "ground_truth": "ground_truth.jsonl",
}

NEEDS_INGEST_TIME = ("transactions", "context_events")


class MissingIngestTime(ValueError):
    """A stream record has no ``ingest_time``, so point-in-time is impossible."""


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _read_parquet(path: Path) -> list[dict[str, Any]]:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError("Reading Parquet needs pyarrow: pip install pyarrow") from exc
    return pq.read_table(path).to_pylist()


def load_table(name: str, source: str | Path) -> list[dict[str, Any]]:
    """Load one logical table from a directory of simulator/storage output.

    ``source`` is a directory. ``<name>.parquet`` is used if present, else the
    simulator's JSONL file. A missing labels file gives an empty table.
    """
    src = Path(source)
    parquet = src / f"{name}.parquet"
    if parquet.exists():
        rows = _read_parquet(parquet)
    else:
        path = src / JSONL_FILES[name]
        if not path.exists():
            if name == "labels":
                return []
            raise FileNotFoundError(path)
        rows = _read_jsonl(path)
    if name in NEEDS_INGEST_TIME:
        missing = sum(1 for r in rows if not r.get("ingest_time"))
        if missing:
            raise MissingIngestTime(
                f"{missing} of {len(rows)} {name} records have no ingest_time. "
                "Without it the ETL cannot tell when a late record arrived, "
                "so it would leak. See docs/WEEK2_CONTRACTS.md section 2."
            )
    return rows


def dedupe(rows: list[dict[str, Any]], key: str = "event_id") -> list[dict[str, Any]]:
    """Keep the first arrival of each id (Ema's ingestion does this too)."""
    seen: dict[str, dict[str, Any]] = {}
    for r in rows:
        k = r[key]
        if k not in seen or r.get("ingest_time", "") < seen[k].get("ingest_time", ""):
            seen[k] = r
    return list(seen.values())


def write_table(rows: list[dict[str, Any]], path: str | Path) -> Path:
    """Write rows as .csv, .jsonl or .parquet (by extension)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.suffix == ".jsonl":
        with p.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    elif p.suffix == ".csv":
        cols = list(rows[0]) if rows else []
        with p.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
    elif p.suffix == ".parquet":
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError("Writing Parquet needs pyarrow: pip install pyarrow") from exc
        pq.write_table(pa.Table.from_pylist(rows), p)
    else:
        raise ValueError(f"unsupported output format: {p.suffix}")
    return p
