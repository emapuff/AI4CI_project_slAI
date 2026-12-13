"""Shared feature definitions: one code path for offline and online.

The offline ETL (T-Anca, Week 2) and the online stream processor
(T-Clementina, Week 2) must compute the *same* features, or the model is
trained on one thing and scored on another. Both should use
:class:`FeatureBuilder`:

- **online**: feed each arriving batch of records to ``process_batch``;
- **offline**: replay the stored history, sorted by ``ingest_time``, through
  the same ``process_batch`` (``etl.pipeline`` does this).

Point-in-time rule (``docs/WEEK2_CONTRACTS.md`` section 4). A transaction is
scored at ``T = its ingest_time``, the moment it arrived. Its features use only:

- transactions with ``ingest_time < T`` (earlier arrivals; the transaction
  itself and others arriving in the same instant are excluded),
- context events with ``ingest_time <= T`` (a context event arriving in the
  same instant counts: the device/login change happens just before the
  purchase, and the simulator emits both in the same step),

and every window is measured on ``event_time`` back from ``T``. A late record
therefore counts only from the moment it arrived, never earlier.

Values that cannot be known (no history yet) are ``None`` = "unknown", not 0.

Run ``python -m etl.features`` to print the feature table used in the docs.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

from simulator.clock import parse_utc_iso

TXN_STREAM = "transactions.raw"
CTX_STREAM = "user.context.events"

TXN_WINDOWS = {"10m": 600, "1h": 3600, "24h": 86400}
CONTEXT_FLAG_WINDOW_SECONDS = 3600
HISTORY_SECONDS = 86400  # longest window; older entries are dropped
CONTEXT_FLAGS = ("vpn_proxy", "new_device", "login_anomaly")

# (name, type, definition) -- the contract shared with the online processor.
FEATURE_SPEC: list[tuple[str, str, str]] = [
    ("amount", "float", "Amount of this transaction."),
    ("hour_of_day", "int", "UTC hour of this transaction's event_time (0-23)."),
    ("channel", "str", "Channel code of this transaction (W/H/C/S/R)."),
    ("merchant_category", "str", "Merchant category of this transaction."),
    ("ip_country_mismatch", "bool", "ip_country differs from billing_country."),
    ("shipping_country_mismatch", "bool", "shipping_country differs from billing_country."),
    ("txn_count_10m", "int", "Earlier transactions on the card with event_time in (T-10m, T]."),
    ("txn_count_1h", "int", "Same, window 1 hour."),
    ("txn_count_24h", "int", "Same, window 24 hours."),
    ("amount_sum_1h", "float", "Sum of amounts of those transactions, window 1 hour."),
    ("amount_sum_24h", "float", "Same, window 24 hours."),
    ("distinct_merchants_1h", "int", "Distinct merchant_id among those transactions, window 1 hour."),
    ("seconds_since_last_txn", "float or None", "T minus the latest event_time of an earlier transaction on the card; None if none."),
    ("card_amount_mean", "float or None", "Mean amount of all earlier transactions on the card; None if none."),
    ("amount_to_card_mean", "float or None", "amount / card_amount_mean; None if no history."),
    ("device_new_for_card", "bool or None", "device_hash never seen on an earlier transaction of the card; None if no history."),
    ("ctx_vpn_proxy_1h", "bool", "A context event with vpn_proxy=true, event_time in (T-1h, T]."),
    ("ctx_new_device_1h", "bool", "A context event with new_device=true, event_time in (T-1h, T]."),
    ("ctx_login_anomaly_1h", "bool", "A context event with login_anomaly=true, event_time in (T-1h, T]."),
    ("ctx_events_24h", "int", "Context events on the card with event_time in (T-24h, T]."),
    ("seconds_since_last_context", "float or None", "Age of the last known context event (T minus its event_time); None if none."),
    ("seconds_since_new_device", "float or None", "T minus the latest device_first_seen of a new-device event; None if none."),
]
FEATURE_NAMES = [name for name, _, _ in FEATURE_SPEC]


def _ts(value: Any) -> datetime:
    return parse_utc_iso(value)


@dataclass
class _TxnEntry:
    event_time: datetime
    amount: float
    merchant_id: str | None


@dataclass
class _CtxEntry:
    event_time: datetime
    flags: tuple[bool, bool, bool]
    device_first_seen: datetime | None


@dataclass
class CardState:
    """Everything known about one card at the current moment."""

    txns: list[_TxnEntry] = field(default_factory=list)  # last 24h by event_time
    ctx: list[_CtxEntry] = field(default_factory=list)  # last 24h by event_time
    amount_sum_all: float = 0.0
    amount_count_all: int = 0
    devices_seen: set[str] = field(default_factory=set)
    last_txn_time: datetime | None = None
    last_ctx_time: datetime | None = None
    last_device_first_seen: datetime | None = None

    def prune(self, now: datetime) -> None:
        cutoff = now - timedelta(seconds=HISTORY_SECONDS)
        if self.txns and self.txns[0].event_time <= cutoff:
            self.txns = [t for t in self.txns if t.event_time > cutoff]
        if self.ctx and self.ctx[0].event_time <= cutoff:
            self.ctx = [c for c in self.ctx if c.event_time > cutoff]


def _max(a: datetime | None, b: datetime | None) -> datetime | None:
    if a is None:
        return b
    if b is None:
        return a
    return max(a, b)


class FeatureBuilder:
    """Per-card state fed in arrival order. Same class online and offline."""

    def __init__(self) -> None:
        self.cards: dict[str, CardState] = defaultdict(CardState)

    # -- state updates -------------------------------------------------
    def add_context(self, ev: dict[str, Any]) -> None:
        st = self.cards[ev["card_id"]]
        et = _ts(ev["event_time"])
        dfs = ev.get("device_first_seen")
        dfs_ts = _ts(dfs) if (dfs and ev.get("new_device")) else None
        st.ctx.append(_CtxEntry(
            et, tuple(bool(ev.get(f, False)) for f in CONTEXT_FLAGS), dfs_ts
        ))
        st.ctx.sort(key=lambda c: c.event_time)  # late events go in place
        st.last_ctx_time = _max(st.last_ctx_time, et)
        st.last_device_first_seen = _max(st.last_device_first_seen, dfs_ts)

    def add_transaction(self, txn: dict[str, Any]) -> None:
        st = self.cards[txn["card_id"]]
        et = _ts(txn["event_time"])
        amount = float(txn.get("amount") or 0.0)
        st.txns.append(_TxnEntry(et, amount, txn.get("merchant_id")))
        st.txns.sort(key=lambda t: t.event_time)
        st.amount_sum_all += amount
        st.amount_count_all += 1
        if txn.get("device_hash"):
            st.devices_seen.add(txn["device_hash"])
        st.last_txn_time = _max(st.last_txn_time, et)

    # -- scoring -------------------------------------------------------
    def features_for(self, txn: dict[str, Any], score_time: datetime) -> dict[str, Any]:
        """Features of ``txn`` from the state *as it is now* (before adding it)."""
        st = self.cards[txn["card_id"]]
        st.prune(score_time)
        T = score_time
        amount = float(txn.get("amount") or 0.0)
        billing = txn.get("billing_country")
        f: dict[str, Any] = {
            "amount": amount,
            "hour_of_day": _ts(txn["event_time"]).hour,
            "channel": txn.get("channel"),
            "merchant_category": txn.get("merchant_category"),
            "ip_country_mismatch": bool(txn.get("ip_country") and billing and txn["ip_country"] != billing),
            "shipping_country_mismatch": bool(txn.get("shipping_country") and billing and txn["shipping_country"] != billing),
        }
        past = [t for t in st.txns if t.event_time <= T]
        for name, secs in TXN_WINDOWS.items():
            lo = T - timedelta(seconds=secs)
            f[f"txn_count_{name}"] = sum(1 for t in past if t.event_time > lo)
        lo_1h = T - timedelta(hours=1)
        lo_24h = T - timedelta(hours=24)
        f["amount_sum_1h"] = round(sum(t.amount for t in past if t.event_time > lo_1h), 2)
        f["amount_sum_24h"] = round(sum(t.amount for t in past if t.event_time > lo_24h), 2)
        f["distinct_merchants_1h"] = len({t.merchant_id for t in past if t.event_time > lo_1h and t.merchant_id})
        f["seconds_since_last_txn"] = (
            (T - st.last_txn_time).total_seconds() if st.last_txn_time is not None else None
        )
        if st.amount_count_all:
            mean = st.amount_sum_all / st.amount_count_all
            f["card_amount_mean"] = round(mean, 4)
            f["amount_to_card_mean"] = round(amount / mean, 4) if mean > 0 else None
            dev = txn.get("device_hash")
            f["device_new_for_card"] = (dev not in st.devices_seen) if dev else None
        else:
            f["card_amount_mean"] = None
            f["amount_to_card_mean"] = None
            f["device_new_for_card"] = None

        lo_ctx = T - timedelta(seconds=CONTEXT_FLAG_WINDOW_SECONDS)
        recent = [c for c in st.ctx if lo_ctx < c.event_time <= T]
        for i, flag in enumerate(CONTEXT_FLAGS):
            f[f"ctx_{flag}_1h"] = any(c.flags[i] for c in recent)
        f["ctx_events_24h"] = sum(1 for c in st.ctx if lo_24h < c.event_time <= T)
        f["seconds_since_last_context"] = (
            (T - st.last_ctx_time).total_seconds() if st.last_ctx_time is not None else None
        )
        f["seconds_since_new_device"] = (
            (T - st.last_device_first_seen).total_seconds()
            if st.last_device_first_seen is not None else None
        )
        return f

    def process_batch(
        self, records: list[dict[str, Any]], arrival_time: datetime | str
    ) -> list[dict[str, Any]]:
        """Apply one batch of records that arrived at ``arrival_time``.

        Order inside the batch: context events first, then every transaction
        is scored, then the transactions are added to the state. Returns one
        feature row per transaction.
        """
        T = _ts(arrival_time)
        txns = [r for r in records if r.get("stream", TXN_STREAM) == TXN_STREAM]
        for r in records:
            if r.get("stream") == CTX_STREAM:
                self.add_context(r)
        rows = []
        for txn in txns:
            row = {
                "event_id": txn["event_id"],
                "card_id": txn["card_id"],
                "user_id": txn.get("user_id"),
                "event_time": txn["event_time"],
                "score_time": txn.get("ingest_time") or arrival_time,
            }
            row.update(self.features_for(txn, T))
            rows.append(row)
        for txn in txns:
            self.add_transaction(txn)
        return rows


def spec_markdown() -> str:
    lines = ["| Feature | Type | Definition |", "|---|---|---|"]
    for name, typ, desc in FEATURE_SPEC:
        lines.append(f"| `{name}` | {typ} | {desc} |")
    return "\n".join(lines)


if __name__ == "__main__":
    print(spec_markdown())
