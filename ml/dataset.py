"""ETL training table -> numeric matrix, and the chronological split.

Unknown values (None / empty) become NaN, which XGBoost treats as "missing"
and routes on its own -- missing context is not turned into a risk signal.
"""

from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from etl.features import FEATURE_NAMES
from simulator.clock import parse_utc_iso

CATEGORICAL = ("channel", "merchant_category")
NUMERIC = [f for f in FEATURE_NAMES if f not in CATEGORICAL]


def load_rows(path: str | Path) -> list[dict[str, Any]]:
    p = Path(path)
    if p.suffix == ".jsonl":
        return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    with p.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _num(v: Any) -> float:
    if v is None or v == "" or v == "None":
        return np.nan
    if isinstance(v, bool) or v in ("True", "False"):
        return 1.0 if v in (True, "True") else 0.0
    return float(v)


def categories(rows: list[dict[str, Any]]) -> dict[str, list[str]]:
    """Category values seen in training; others become all-zero (unknown)."""
    return {c: sorted({str(r[c]) for r in rows if r.get(c) not in (None, "")}) for c in CATEGORICAL}


def column_names(cats: dict[str, list[str]]) -> list[str]:
    return NUMERIC + [f"{c}={v}" for c in CATEGORICAL for v in cats[c]]


def to_matrix(rows: list[dict[str, Any]], cats: dict[str, list[str]]) -> np.ndarray:
    cols = column_names(cats)
    index = {name: i for i, name in enumerate(cols)}
    X = np.full((len(rows), len(cols)), np.nan)
    for i, r in enumerate(rows):
        for j, f in enumerate(NUMERIC):
            X[i, j] = _num(r.get(f))
        for c in CATEGORICAL:
            for v in cats[c]:
                X[i, index[f"{c}={v}"]] = 0.0
            key = f"{c}={r.get(c)}"
            if key in index:
                X[i, index[key]] = 1.0
    return X


def labels(rows: list[dict[str, Any]]) -> np.ndarray:
    return np.array([int(float(r["is_fraud"])) for r in rows])


def arrival_key(r: dict[str, Any]) -> tuple[datetime, int]:
    """Same order as ``etl.features.arrival_key``: arrival time, then ``ingest_seq`` (-1 if missing)."""
    seq = r.get("ingest_seq")
    return (parse_utc_iso(r["score_time"]), int(float(seq)) if seq not in (None, "", "None") else -1)


def chronological_split(rows: list[dict[str, Any]], fractions: tuple[float, ...]) -> tuple[list, ...]:
    """Consecutive time periods, oldest first (e.g. train / validation / calibration / test).

    Order = arrival order: ``score_time`` (arrival time), then ``ingest_seq``
    for payments arriving in the same instant. A table without ``ingest_seq``
    keeps its file order inside a tie (the ETL writes rows in arrival order).
    """
    rows = sorted(rows, key=arrival_key)
    n, parts, start, acc = len(rows), [], 0, 0.0
    for i, f in enumerate(fractions):
        acc += f
        end = n if i == len(fractions) - 1 else int(n * acc)
        parts.append(rows[start:end])
        start = end
    return tuple(parts)
