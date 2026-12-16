"""Parquet sink (T08): validated records go to the lake for replay and offline training.

The layout is the one the ETL reads (``etl/loader.py``, docs/WEEK2_CONTRACTS.md section 6)::

    <lake>/transactions/date=YYYY-MM-DD/    partitioned by ingest_time
    <lake>/context_events/date=YYYY-MM-DD/  partitioned by ingest_time
    <lake>/labels/date=YYYY-MM-DD/          partitioned by label_time

so ``python -m etl.pipeline --input <lake>`` works on it directly. After a crash a record can be
written twice (see ``ingestion.dedup``): :func:`read_events` and the ETL both drop repeats.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from datetime import date
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc

from infra import lake
from ingestion.contracts import (
    ALL_STREAMS,
    FIELDS_BY_STREAM,
    ID_FIELD,
    STREAM_CONTEXT,
    STREAM_LABELS,
    STREAM_TRANSACTIONS,
    ValidEvent,
)

logger = logging.getLogger(__name__)

LAKE_TABLES: dict[str, str] = {
    STREAM_TRANSACTIONS: "transactions",
    STREAM_CONTEXT: "context_events",
    STREAM_LABELS: "labels",
}

_TIMESTAMP = pa.timestamp("ms", tz="UTC")
_TYPES: dict[str, pa.DataType] = {
    "event_time": _TIMESTAMP,
    "ingest_time": _TIMESTAMP,
    "device_first_seen": _TIMESTAMP,
    "label_time": _TIMESTAMP,
    "ingest_seq": pa.int64(),
    "amount": pa.float64(),
    "vpn_proxy": pa.bool_(),
    "new_device": pa.bool_(),
    "login_anomaly": pa.bool_(),
}
ARROW_SCHEMAS: dict[str, pa.Schema] = {
    stream: pa.schema([pa.field(name, _TYPES.get(name, pa.string())) for name in FIELDS_BY_STREAM[stream]])
    for stream in ALL_STREAMS
}


def _time_field(stream: str) -> str:
    return "label_time" if stream == STREAM_LABELS else "ingest_time"


class ParquetEventSink:
    """Buffers validated records per stream and appends them to the Parquet lake."""

    def __init__(self, lake_uri: str | None = None, *, flush_rows: int = 50_000) -> None:
        if flush_rows < 1:
            raise ValueError("flush_rows must be >= 1")
        self._lake_uri = lake_uri
        self._flush_rows = flush_rows
        self._buffers: dict[str, list[dict[str, Any]]] = {stream: [] for stream in ALL_STREAMS}

    def write(self, events: Sequence[ValidEvent]) -> None:
        """Buffer records; flush a stream once its buffer reaches ``flush_rows``."""
        for event in events:
            buffer = self._buffers[event.stream]
            buffer.append(event.data)
            if len(buffer) >= self._flush_rows:
                self._flush_stream(event.stream)

    def flush(self) -> None:
        """Write every non-empty buffer to the lake."""
        for stream in self._buffers:
            self._flush_stream(stream)

    def close(self) -> None:
        self.flush()

    def _flush_stream(self, stream: str) -> None:
        rows = self._buffers[stream]
        if not rows:
            return
        written = lake.write_records(
            LAKE_TABLES[stream],
            rows,
            partition_by=_time_field(stream),
            schema=ARROW_SCHEMAS[stream],
            lake_uri=self._lake_uri,
        )
        # Clear only after a successful write so a failure keeps the rows buffered.
        self._buffers[stream] = []
        logger.debug("wrote %d rows to %s", written, LAKE_TABLES[stream])


def read_events(
    stream: str,
    *,
    start_date: date | str | None = None,
    end_date: date | str | None = None,
    lake_uri: str | None = None,
) -> pa.Table:
    """Read a stream in arrival order: (ingest_time, ingest_seq), or label_time for labels.

    Repeated ids keep only the first arrival. The dates select on the partition date.
    """
    table = lake.read_stream(LAKE_TABLES[stream], start_date=start_date, end_date=end_date, lake_uri=lake_uri)
    table = table.select(list(FIELDS_BY_STREAM[stream]))
    tie_break = "label_id" if stream == STREAM_LABELS else "ingest_seq"
    table = table.sort_by([(_time_field(stream), "ascending"), (tie_break, "ascending")])
    rows = pa.table({"id": table[ID_FIELD[stream]], "row": pa.array(range(table.num_rows), type=pa.int64())})
    first = rows.group_by("id", use_threads=False).aggregate([("row", "min")])["row_min"]
    return table.take(first.take(pc.sort_indices(first)))
