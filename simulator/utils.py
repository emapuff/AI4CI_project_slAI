"""Small helpers shared by the T03 fraud scenarios and the T05 context stream.

Kept out of ``models.py`` / ``transactions.py`` because those are owned by the
engine (T02).
"""

from __future__ import annotations

from datetime import datetime

import numpy as np

from simulator.clock import format_utc_iso_ms


def iso_z(dt: datetime) -> str:
    """UTC ISO 8601 with milliseconds and a ``Z`` suffix (``2026-12-14T18:42:07.312Z``)."""
    return format_utc_iso_ms(dt)


def rng_hex(rng: np.random.Generator, n_bytes: int) -> str:
    """Deterministic hex id from the seeded RNG (never uuid4, so runs reproduce)."""
    return rng.bytes(n_bytes).hex()


def txn_is_fraud(txn: dict) -> bool:
    """Ground-truth fraud flag of a step transaction.

    The engine hands generators the step's records while ``_truth`` is still
    attached (it is removed only when the record is written).
    """
    truth = txn.get("_truth")
    if truth is not None:
        return bool(truth.get("is_fraud", False))
    return bool(txn.get("_is_fraud", False))
