"""Point-in-time label join: what was known about each transaction at ``as_of``.

Label records (``docs/WEEK2_CONTRACTS.md`` section 3)::

    {label_id, event_id, card_id, label, label_source, label_time}

    label        fraud | legit | uncertain
    label_source fraud_report | alert_reply | alert_timeout

Only labels with ``label_time <= as_of`` are used. Then, per transaction:

1. ``fraud`` if any known label says fraud. A confirmed fraud report is final:
   a later "it was me" cannot undo it, and a victim may confirm an alert by
   mistake and report the fraud later.
2. else ``legit`` if a known label says legit (the user confirmed the alert).
3. else ``uncertain`` if the alert timed out. A timeout is not proof of fraud,
   and not proof of a good payment either.
4. else ``legit`` with source ``matured`` if the transaction is older than
   the maturity window: no report arrived in that time. The window must be at
   least the longest report delay, or reported fraud would first be exported
   as legit.
5. else ``pending``: the answer is not known yet.

Among several labels of the winning kind, the earliest ``label_time`` (then
``label_id``) is kept, which is when that answer first became known.

Only ``fraud`` and ``legit`` rows are trainable; ``etl.pipeline`` writes them
to the training file and keeps all rows in a separate snapshot.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

from simulator.clock import format_utc_iso_ms, parse_utc_iso

PRECEDENCE = {"fraud": 0, "legit": 1, "uncertain": 2}
TRAINABLE = ("fraud", "legit")
LABEL_VALUES = ("fraud", "legit", "uncertain", "pending")


def resolve_labels(
    rows: list[dict[str, Any]],
    labels: list[dict[str, Any]],
    as_of: datetime,
    maturity_days: float,
) -> list[dict[str, Any]]:
    """Add ``label``, ``label_source``, ``label_time`` and ``is_fraud`` to each row."""
    best: dict[str, tuple[tuple, dict[str, Any]]] = {}
    for lab in labels:
        if lab["label"] not in PRECEDENCE:
            raise ValueError(f"unknown label value {lab['label']!r} in {lab.get('label_id')}")
        lt = parse_utc_iso(lab["label_time"])
        if lt > as_of:
            continue  # not known yet at as_of
        key = (PRECEDENCE[lab["label"]], lt, str(lab.get("label_id", "")))
        eid = lab["event_id"]
        if eid not in best or key < best[eid][0]:
            best[eid] = (key, lab)

    maturity = timedelta(days=maturity_days)
    out = []
    for row in rows:
        r = dict(row)
        if row["event_id"] in best:
            lab = best[row["event_id"]][1]
            r.update(label=lab["label"], label_source=lab["label_source"], label_time=lab["label_time"])
        else:
            matured_at = parse_utc_iso(row["event_time"]) + maturity
            if matured_at <= as_of:
                r.update(label="legit", label_source="matured", label_time=format_utc_iso_ms(matured_at))
            else:
                r.update(label="pending", label_source=None, label_time=None)
        r["is_fraud"] = {"fraud": 1, "legit": 0}.get(r["label"])
        out.append(r)
    return out
