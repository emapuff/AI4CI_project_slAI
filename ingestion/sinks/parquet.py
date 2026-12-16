"""Parquet event sink (T08): validated events go to the lake for replay and offline training.

Rows are ``run_id``, the stream's ``FIELDS_BY_STREAM`` columns in order, then
``payload_hash``. The lake stream names are the raw stream names. After a crash
an event can be written twice (see ``ingestion.dedup``), so :func:`read_events`
drops repeated ``(run_id, event_id)`` keeping the earliest ``ingest_time``.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from datetime import date
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc

from infra import lake
from ingestion.contracts import FIELDS_BY_STREAM, STREAMS, ValidEvent

logger = logging.getLogger(__name__)

_TIMESTAMP = pa.timestamp("ms", tz="UTC")
_TYPES: dict[str, pa.DataType] = {
    "event_time": _TIMESTAMP,
    "ingest_time": _TIMESTAMP,
    "device_first_seen": _TIMESTAMP,
    "amount": pa.float64(),
    "vpn_proxy": pa.bool_(),
    "new_device": pa.bool_(),
    "login_anomaly": pa.bool_(),
}


def _build_schema(stream: str) -> pa.Schema:
    fields = [pa.field("run_id", pa.string())]
    fields += [pa.field(name, _TYPES.get(name, pa.string())) for name in FIELDS_BY_STREAM[stream]]
    fields.append(pa.field("payload_hash", pa.string()))
    return pa.schema(fields)


ARROW_SCHEMAS: dict[str, pa.Schema] = {stream: _build_schema(stream) for stream in STREAMS}


class ParquetEventSink:
    """Buffers validated events per stream and appends them to the Parquet lake."""

    def __init__(self, lake_uri: str | None = None, *, flush_rows: int = 50_000) -> None:
        if flush_rows < 1:
            raise ValueError("flush_rows must be >= 1")
        self._lake_uri = lake_uri
        self._flush_rows = flush_rows
        self._buffers: dict[str, list[dict[str, Any]]] = {stream: [] for stream in STREAMS}

    def write(self, events: Sequence[ValidEvent]) -> None:
        """Buffer events; flush a stream once its buffer reaches ``flush_rows``."""
        for event in events:
            if event.stream not in self._buffers:
                raise ValueError(f"unknown stream: {event.stream!r}")
            row: dict[str, Any] = {"run_id": event.run_id}
            for name in FIELDS_BY_STREAM[event.stream]:
                row[name] = event.data.get(name)
            row["payload_hash"] = event.payload_hash
            buffer = self._buffers[event.stream]
            buffer.append(row)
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
            stream, rows, schema=ARROW_SCHEMAS[stream], lake_uri=self._lake_uri
        )
        # Clear only after a successful write so a failure keeps the rows buffered.
        self._buffers[stream] = []
        logger.debug("wrote %d rows to lake stream %s", written, stream)


def read_events(
    stream: str,
    *,
    run_id: str | None = None,
    start_date: date | str | None = None,
    end_date: date | str | None = None,
    lake_uri: str | None = None,
) -> pa.Table:
    """Read events in replay order: sorted by (ingest_time, event_id).

    Repeated (run_id, event_id) rows keep only the one with the earliest ingest_time.
    """
    table = lake.read_stream(stream, start_date=start_date, end_date=end_date, lake_uri=lake_uri)
    if lake.PARTITION_COLUMN in table.column_names:
        table = table.drop_columns([lake.PARTITION_COLUMN])
    if run_id is not None:
        table = table.filter(pc.equal(table["run_id"], run_id))
    if table.num_rows == 0:
        return table
    table = table.sort_by([("ingest_time", "ascending"), ("event_id", "ascending")])
    # After sorting, the first row per key has the earliest ingest_time.
    indexed = table.select(["run_id", "event_id"]).append_column(
        "_row", pa.array(range(table.num_rows), type=pa.int64())
    )
    first = indexed.group_by(["run_id", "event_id"], use_threads=False).aggregate([("_row", "min")])
    keep = pc.sort_indices(first["_row_min"])
    rows = pc.take(first["_row_min"], keep)
    if len(rows) == table.num_rows:
        return table
    return table.take(rows)
