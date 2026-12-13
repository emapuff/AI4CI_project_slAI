"""Read and write the ETL's tables. The only file that knows about storage.

Today the tables come from the simulator's JSONL files. When Ema's storage
exists (``docs/WEEK2_CONTRACTS.md`` section 6), only :func:`load_table`
changes; the rest of the ETL stays the same.

Supported now, per logical table ``<name>`` in a source directory:

- ``<name>/``: a folder of Parquet files, partitioned or not
  (e.g. ``transactions/date=2026-12-14/part-0.parquet``), needs pyarrow;
- ``<name>.parquet``: one Parquet file, needs pyarrow;
- the simulator's JSONL file(s). Labels can be split over several files
  (``labels.fraud_report.jsonl``, later ``labels.alerts.jsonl``), so every
  producer writes its own file and none overwrites another.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

# logical table name -> simulator output file pattern
JSONL_FILES = {
    "transactions": "transactions.raw.jsonl",
    "context_events": "user.context.events.jsonl",
    "labels": "labels*.jsonl",
    "ground_truth": "ground_truth.jsonl",
}

NEEDS_INGEST_TIME = ("transactions", "context_events")


class MissingIngestTime(ValueError):
    """A stream record has no ``ingest_time``, so point-in-time is impossible."""


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _pyarrow():
    try:
        import pyarrow  # noqa: F401
        import pyarrow.dataset as ds
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError("Parquet needs pyarrow: pip install pyarrow") from exc
    return ds, pq


def _rows_from_arrow(table) -> list[dict[str, Any]]:
    rows = table.to_pylist()
    # Arrow gives datetime objects; the ETL works on the ISO strings of the streams
    from simulator.clock import format_utc_iso_ms
    from datetime import datetime

    for r in rows:
        for k, v in r.items():
            if isinstance(v, datetime):
                r[k] = format_utc_iso_ms(v)
    return rows


def load_table(name: str, source: str | Path) -> list[dict[str, Any]]:
    """Load one logical table from a source directory. Missing labels give []."""
    src = Path(source)
    folder, single = src / name, src / f"{name}.parquet"
    if folder.is_dir():
        ds, _ = _pyarrow()
        rows = _rows_from_arrow(ds.dataset(folder, format="parquet", partitioning="hive").to_table())
        for r in rows:
            r.pop("date", None)  # partition column, not a record field
    elif single.exists():
        _, pq = _pyarrow()
        rows = _rows_from_arrow(pq.read_table(single))
    else:
        files = sorted(src.glob(JSONL_FILES[name]))
        if not files:
            if name == "labels":
                return []
            raise FileNotFoundError(src / JSONL_FILES[name])
        rows = [r for f in files for r in _read_jsonl(f)]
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
    from etl.features import arrival_key

    seen: dict[str, dict[str, Any]] = {}
    for r in rows:
        k = r[key]
        if k not in seen or arrival_key(r) < arrival_key(seen[k]):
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
            w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")  # same bytes on every OS, so the table hash is portable
            w.writeheader()
            w.writerows(rows)
    elif p.suffix == ".parquet":
        _, pq = _pyarrow()
        import pyarrow as pa

        pq.write_table(pa.Table.from_pylist(rows), p)
    else:
        raise ValueError(f"unsupported output format: {p.suffix}")
    return p
