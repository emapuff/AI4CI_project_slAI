"""PostgreSQL connection helper.

Usage::

    from infra.postgres import connect

    with connect() as conn:
        rows = conn.execute("SELECT 1").fetchall()

The connection commits when the ``with`` block ends without an error and rolls
back otherwise (psycopg 3 behaviour).
"""

from __future__ import annotations

from typing import Any

import psycopg

from infra.settings import Settings, load_settings


def connect(settings: Settings | None = None, **kwargs: Any) -> psycopg.Connection:
    """Open a connection to the project database.

    Extra keyword arguments go to ``psycopg.connect`` and override the settings,
    for example ``autocommit=True`` or ``connect_timeout=2``.
    """
    s = settings or load_settings()
    params: dict[str, Any] = {
        "host": s.postgres_host,
        "port": s.postgres_port,
        "dbname": s.postgres_db,
        "user": s.postgres_user,
        "password": s.postgres_password,
        "connect_timeout": 5,
    }
    params.update(kwargs)
    return psycopg.connect(**params)


def server_info(settings: Settings | None = None) -> dict[str, str]:
    """Return the database name, server version and session time zone."""
    with connect(settings) as conn:
        database, version, timezone = conn.execute(
            "SELECT current_database(), current_setting('server_version'),"
            " current_setting('TimeZone')"
        ).fetchone()
    return {"database": database, "server_version": version, "timezone": timezone}
