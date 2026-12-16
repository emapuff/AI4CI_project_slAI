"""Parquet storage for raw event logs (the "lake").

Layout, one folder per table, partitioned by the UTC date of one time column
(``ingest_time`` by default, so a late record lands in the day it arrived)::

    <LAKE_URI>/<table>/date=YYYY-MM-DD/part-<write id>-<n>.parquet

``LAKE_URI`` is a local folder by default (``data/lake``, git-ignored; relative
paths start at the repo root). Any URI pyarrow understands also works, for
example ``s3://bucket/lake`` for object storage.

Every :func:`write_records` call adds new files and never rewrites old ones, so
the lake is append-only. Column types are inferred from the records unless a
``schema`` is passed; reading unifies the types of all files, so a column that
was all null in one batch and filled in another reads back fine.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.fs as pafs

from infra.settings import REPO_ROOT, load_settings

PARTITION_COLUMN = "date"
PARTITION_SCHEMA = pa.schema([(PARTITION_COLUMN, pa.string())])
_PARTITIONING = ds.partitioning(PARTITION_SCHEMA, flavor="hive")


def resolve_lake(lake_uri: str | None = None) -> tuple[pafs.FileSystem, str]:
    """Return the filesystem and root path of the lake."""
    uri = lake_uri or load_settings().lake_uri
    if "://" in uri:
        return pafs.FileSystem.from_uri(uri)
    path = Path(uri)
    if not path.is_absolute():
        path = REPO_ROOT / path
    return pafs.LocalFileSystem(), path.as_posix()


def write_records(
    stream: str,
    records: Iterable[Mapping[str, Any]],
    *,
    partition_by: str = "ingest_time",
    schema: pa.Schema | None = None,
    lake_uri: str | None = None,
) -> int:
    """Append records to ``stream`` and return how many were written.

    Every record needs the ``partition_by`` time (ISO 8601 string or ``datetime``).
    Records may have different keys: missing values are stored as null.
    """
    _check_stream_name(stream)
    rows = []
    for rec in records:
        row = dict(rec)
        if row.get(partition_by) is None:
            raise ValueError(f"record without {partition_by}: {rec!r}")
        row[PARTITION_COLUMN] = _utc_date(row[partition_by])
        rows.append(row)
    if not rows:
        return 0

    if schema is None:
        # Union of keys in first-seen order. Table.from_pylist would only use
        # the keys of the first record and silently drop the others.
        columns: dict[str, None] = {}
        for row in rows:
            columns.update(dict.fromkeys(row))
        table = pa.Table.from_pydict({c: [row.get(c) for row in rows] for c in columns})
    else:
        if PARTITION_COLUMN not in schema.names:
            schema = schema.append(pa.field(PARTITION_COLUMN, pa.string()))
        table = pa.Table.from_pylist(rows, schema=schema)

    fs, root = resolve_lake(lake_uri)
    ds.write_dataset(
        table,
        base_dir=f"{root}/{stream}",
        filesystem=fs,
        format="parquet",
        partitioning=_PARTITIONING,
        basename_template=f"part-{uuid4().hex}-{{i}}.parquet",
        existing_data_behavior="overwrite_or_ignore",
    )
    return table.num_rows


def read_stream(
    stream: str,
    *,
    start_date: date | str | None = None,
    end_date: date | str | None = None,
    columns: list[str] | None = None,
    lake_uri: str | None = None,
) -> pa.Table:
    """Read a stream, optionally only the dates from ``start_date`` to ``end_date`` (inclusive).

    Raises ``FileNotFoundError`` if nothing was ever written to the stream.
    """
    _check_stream_name(stream)
    fs, root = resolve_lake(lake_uri)
    base = f"{root}/{stream}"
    if fs.get_file_info(base).type == pafs.FileType.NotFound:
        raise FileNotFoundError(f"no data for stream {stream!r} in lake {root}")

    dataset = ds.dataset(base, filesystem=fs, format="parquet", partitioning=_PARTITIONING)
    schemas = [fragment.physical_schema for fragment in dataset.get_fragments()]
    unified = pa.unify_schemas([*schemas, PARTITION_SCHEMA], promote_options="permissive")
    dataset = ds.dataset(
        base, filesystem=fs, format="parquet", partitioning=_PARTITIONING, schema=unified
    )

    condition = None
    if start_date is not None:
        condition = ds.field(PARTITION_COLUMN) >= _date_str(start_date)
    if end_date is not None:
        upper = ds.field(PARTITION_COLUMN) <= _date_str(end_date)
        condition = upper if condition is None else condition & upper
    return dataset.to_table(columns=columns, filter=condition)


def list_streams(lake_uri: str | None = None) -> list[str]:
    """Names of the streams that have data in the lake."""
    fs, root = resolve_lake(lake_uri)
    infos = fs.get_file_info(pafs.FileSelector(root, allow_not_found=True))
    return sorted(i.base_name for i in infos if i.type == pafs.FileType.Directory)


def delete_stream(stream: str, lake_uri: str | None = None) -> None:
    """Delete all data of a stream. Does nothing if the stream has no data."""
    _check_stream_name(stream)
    fs, root = resolve_lake(lake_uri)
    base = f"{root}/{stream}"
    if fs.get_file_info(base).type != pafs.FileType.NotFound:
        fs.delete_dir(base)


def _check_stream_name(stream: str) -> None:
    if not stream or stream in {".", ".."} or any(c in stream for c in "/\\="):
        raise ValueError(f"invalid stream name: {stream!r}")


def _utc_date(value: Any) -> str:
    """UTC date (YYYY-MM-DD) of a timestamp."""
    if isinstance(value, datetime):
        if value.tzinfo is not None:
            value = value.astimezone(timezone.utc)
        return value.date().isoformat()
    if isinstance(value, str):
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return _utc_date(parsed)
    raise ValueError(f"time must be an ISO 8601 string or datetime, got {value!r}")


def _date_str(value: date | str) -> str:
    if isinstance(value, datetime):
        return _utc_date(value)
    if isinstance(value, date):
        return value.isoformat()
    return date.fromisoformat(value).isoformat()
