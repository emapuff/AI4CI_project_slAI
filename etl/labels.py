"""Point-in-time label join: what was known about each transaction at ``as_of``.

Label records (``docs/WEEK2_CONTRACTS.md`` section 3)::

    {label_id, event_id, card_id, label, label_source, label_time}

    label        fraud | legit | uncertain
    label_source fraud_report | alert_reply | alert_timeout

Rules, applied per transaction with only the labels whose ``label_time`` is
at or before ``as_of``:

1. A definite label (``fraud`` / ``legit``) wins. If there are several, the
   latest one wins, since later information corrects earlier information.
2. Otherwise an ``uncertain`` label (alert timeout) stays ``uncertain``. A
   timeout is not proof of fraud, and it is not proof of a good payment either.
3. Otherwise, if the transaction is older than the maturity window, it is
   ``legit`` with source ``matured``: no report arrived in that time.
4. Otherwise it is ``pending``: the answer is not known yet. A pending row is
   *not* legitimate, and training must leave it out.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

from simulator.clock import format_utc_iso_ms, parse_utc_iso

DEFINITE = ("fraud", "legit")
LABEL_VALUES = ("fraud", "legit", "uncertain", "pending")


def resolve_labels(
    rows: list[dict[str, Any]],
    labels: list[dict[str, Any]],
    as_of: datetime,
    maturity_days: float,
) -> list[dict[str, Any]]:
    """Add ``label``, ``label_source``, ``label_time`` and ``is_fraud`` to each row."""
    definite: dict[str, dict[str, Any]] = {}
    uncertain: dict[str, dict[str, Any]] = {}
    for lab in labels:
        lt = parse_utc_iso(lab["label_time"])
        if lt > as_of:
            continue  # not known yet at as_of
        eid = lab["event_id"]
        if lab["label"] in DEFINITE:
            prev = definite.get(eid)
            if prev is None or lt >= parse_utc_iso(prev["label_time"]):
                definite[eid] = lab
        elif lab["label"] == "uncertain":
            uncertain.setdefault(eid, lab)
        else:
            raise ValueError(f"unknown label value {lab['label']!r} in {lab.get('label_id')}")

    maturity = timedelta(days=maturity_days)
    out = []
    for row in rows:
        eid = row["event_id"]
        r = dict(row)
        if eid in definite:
            lab = definite[eid]
            r.update(label=lab["label"], label_source=lab["label_source"], label_time=lab["label_time"])
        elif eid in uncertain:
            lab = uncertain[eid]
            r.update(label="uncertain", label_source=lab["label_source"], label_time=lab["label_time"])
        else:
            matured_at = parse_utc_iso(row["event_time"]) + maturity
            if matured_at <= as_of:
                r.update(label="legit", label_source="matured", label_time=format_utc_iso_ms(matured_at))
            else:
                r.update(label="pending", label_source=None, label_time=None)
        r["is_fraud"] = {"fraud": 1, "legit": 0}.get(r["label"])
        out.append(r)
    return out
