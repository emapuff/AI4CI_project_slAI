"""How long the routing tier needs per payment (T15), on a stored simulator run.

1. One payment at a time: the time inside the router, split into features and scoring.
2. Under load: payments arrive on a schedule that does not wait for the router. It takes whatever has
   arrived as one batch, like a Kafka poll, and the latency runs from the *scheduled* arrival to the
   decision. A slow batch therefore makes the payments behind it late, as it would in production.
"""

from __future__ import annotations

import os
import platform
import time
from bisect import bisect_right
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import xgboost

from etl.features import CTX_STREAM, TXN_STREAM, arrival_key
from etl.loader import load_table
from ml.score import Scorer
from routing.router import Router
from routing.service import BATCH_SIZE

TARGET_MS = 100.0
LIMIT_MS = 300.0
RATES = (1_000, 3_000)  # payments per second, average and peak (docs/"Data Sources - updated.docx")
LOAD_SECONDS = 20
WARM_UP_PAYMENTS = 500
SINGLE_PAYMENTS = 5_000

NOT_MEASURED = (
    "Not in these numbers: the network, Kafka (reading and decoding the records, filling the queues, "
    "committing offsets) and PostgreSQL (storing the decisions)."
)


def load_records(source: str | Path) -> list[dict[str, Any]]:
    """Both streams of a stored run, in arrival order."""
    records = [{**r, "stream": TXN_STREAM} for r in load_table("transactions", source)]
    records += [{**r, "stream": CTX_STREAM} for r in load_table("context_events", source)]
    return sorted(records, key=arrival_key)


class _TimedScorer:
    """The real scorer, remembering how long its last call took."""

    def __init__(self, scorer: Scorer) -> None:
        self._scorer = scorer
        self.meta = scorer.meta
        self.risk_band = scorer.risk_band
        self.seconds = 0.0

    def score_many(self, rows: list[dict[str, Any]]) -> np.ndarray:
        start = time.perf_counter()
        scores = self._scorer.score_many(rows)
        self.seconds = time.perf_counter() - start
        return scores


def _percentiles(seconds: Sequence[float]) -> dict[str, float]:
    ms = np.asarray(seconds) * 1000
    p50, p95, p99 = np.percentile(ms, [50, 95, 99])
    return {"p50": round(p50, 3), "p95": round(p95, 3), "p99": round(p99, 3), "max": round(ms.max(), 3)}


def one_at_a_time(scorer: Scorer, records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Time inside the router for single payments. ``scorer`` must be fresh, for the cold first call."""
    timed = _TimedScorer(scorer)
    router = Router(timed)
    totals, scoring = [], []
    for record in records:
        start = time.perf_counter()
        routed = router.process([record])
        total = time.perf_counter() - start
        if routed:
            totals.append(total)
            scoring.append(timed.seconds)
            if len(totals) == WARM_UP_PAYMENTS + SINGLE_PAYMENTS:
                break
    warm_totals, warm_scoring = np.array(totals[WARM_UP_PAYMENTS:]), np.array(scoring[WARM_UP_PAYMENTS:])
    return {
        "payments": len(warm_totals),
        "cold_first_payment_ms": round(totals[0] * 1000, 3),
        "features_ms": _percentiles(warm_totals - warm_scoring),  # and building the result
        "scoring_ms": _percentiles(warm_scoring),
        "total_ms": _percentiles(warm_totals),
    }


def under_load(router: Any, records: Sequence[dict[str, Any]], rate: float, seed: int = 0) -> dict[str, Any]:
    """Latency per payment, waiting included, for random arrivals at ``rate`` payments per second."""
    is_payment = np.array([r["stream"] == TXN_STREAM for r in records])
    payment_times = np.random.default_rng(seed).exponential(1 / rate, is_payment.sum()).cumsum()
    # A context event arrives together with the payment before it: extra work, but not counted as a payment.
    arrivals = payment_times[np.maximum(is_payment.cumsum() - 1, 0)].tolist()

    decided = np.empty(len(records))
    largest_batch = 0
    done = 0
    start = time.perf_counter()
    while done < len(records):
        waiting = bisect_right(arrivals, time.perf_counter() - start)
        if waiting == done:
            time.sleep(max(0.0, arrivals[done] - (time.perf_counter() - start)))
            continue
        batch = records[done : min(waiting, done + BATCH_SIZE)]
        router.process(batch)
        decided[done : done + len(batch)] = time.perf_counter() - start
        done += len(batch)
        largest_batch = max(largest_batch, len(batch))

    # Records that were still undecided when the last one arrived, the batch in progress included. The router
    # kept up if they fit in one poll.
    backlog = int((decided > arrivals[-1]).sum())
    return {
        "payments_per_second": rate,
        "payments": int(is_payment.sum()),
        "latency_ms": _percentiles((decided - arrivals)[is_payment]),
        "largest_batch": largest_batch,
        "backlog_at_end": backlog,
        "kept_up": backlog <= BATCH_SIZE,
    }


def verdict(p95_ms: float, backlog: int) -> str:
    if backlog > BATCH_SIZE:
        return (
            f"FAIL: {backlog} records were still undecided when the last one arrived, more than one poll "
            f"({BATCH_SIZE}); p95 {p95_ms:.1f} ms"
        )
    if p95_ms <= TARGET_MS:
        return f"PASS: p95 {p95_ms:.1f} ms is within the {TARGET_MS:.0f} ms target"
    if p95_ms <= LIMIT_MS:
        return f"PASS: p95 {p95_ms:.1f} ms is over the {TARGET_MS:.0f} ms target but within the {LIMIT_MS:.0f} ms limit"
    return f"FAIL: p95 {p95_ms:.1f} ms is over the {LIMIT_MS:.0f} ms limit"


def measure(source: str | Path) -> dict[str, Any]:
    """The whole T15 report."""
    records = load_records(source)
    scorer = Scorer.load()
    single = one_at_a_time(scorer, records)  # first: it reports the cold call
    payments_seen = np.cumsum([r["stream"] == TXN_STREAM for r in records]).tolist()
    load = [
        under_load(Router(scorer), records[: bisect_right(payments_seen, rate * LOAD_SECONDS)], rate)
        for rate in RATES
    ]
    worst = max(single["total_ms"]["p95"], *(r["latency_ms"]["p95"] for r in load))
    return {
        "input": str(source),
        "model_version": scorer.meta["version"],
        "machine": {
            "cpu": platform.processor(),
            "logical_cpus": os.cpu_count(),
            "os": platform.platform(),
            "python": platform.python_version(),
            "xgboost": xgboost.__version__,
        },
        "one_at_a_time": single,
        "under_load": load,
        "budget_ms": {"target": TARGET_MS, "limit": LIMIT_MS},
        "verdict": verdict(worst, max(r["backlog_at_end"] for r in load)),
        "not_measured": NOT_MEASURED,
    }
