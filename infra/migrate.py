"""Apply the SQL migrations in ``db/migrations`` to the project database.

Run from the repo root (after ``docker compose up -d postgres``)::

    python -m infra.migrate

Migrations are files named ``NNN_<description>.sql``, applied once each in name order, each in
its own transaction, and recorded in ``schema_migrations`` with their sha256 checksum. The
version of a migration is its file name without ``.sql`` (``001_core_schema``). An applied file
must never change (a changed checksum raises :class:`MigrationError`): add a new file instead.

A session-level advisory lock serializes concurrent runners (several services starting at once):
the second runner waits, then sees the migrations already applied and applies nothing.
"""

from __future__ import annotations

from collections.abc import Sequence
import hashlib
import logging
from pathlib import Path
import re
import sys

import psycopg
from psycopg.pq import TransactionStatus

from infra.settings import REPO_ROOT

logger = logging.getLogger(__name__)

MIGRATIONS_DIR = REPO_ROOT / "db" / "migrations"

# Fixed key of the advisory lock held while migrating: the bytes b"slai-mig" as a bigint.
LOCK_KEY = 0x736C61692D6D6967

_FILE_PATTERN = re.compile(r"^\d{3}_.+\.sql$")

_CREATE_MIGRATIONS_TABLE = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    version text PRIMARY KEY,
    checksum text NOT NULL,
    applied_at timestamptz NOT NULL DEFAULT now()
)
"""


class MigrationError(RuntimeError):
    """A migration cannot be applied safely (changed after it was applied, or a busy connection)."""


def migration_files(directory: Path | str = MIGRATIONS_DIR) -> list[Path]:
    """The ``NNN_*.sql`` files of ``directory``, sorted by name."""
    return sorted(
        (path for path in Path(directory).iterdir() if path.is_file() and _FILE_PATTERN.match(path.name)),
        key=lambda path: path.name,
    )


def checksum(content: bytes) -> str:
    """sha256 hex digest of a migration file, independent of CRLF/LF line endings (git autocrlf)."""
    return hashlib.sha256(content.replace(b"\r\n", b"\n")).hexdigest()


def apply_migrations(conn: psycopg.Connection, directory: Path | str = MIGRATIONS_DIR) -> list[str]:
    """Apply the migrations of ``directory`` that ``conn``'s database does not have yet.

    Returns the versions applied by this call, in order (empty when up to date). Raises
    :class:`MigrationError` if an applied file changed, and re-raises the database error of a
    failing migration (that migration is rolled back; earlier ones stay applied).
    ``conn`` must not be inside a transaction; it may be in autocommit mode or not.
    """
    if conn.info.transaction_status != TransactionStatus.IDLE:
        raise MigrationError("apply_migrations needs a connection with no open transaction")
    files = [(path.stem, path.read_bytes()) for path in migration_files(directory)]

    with conn.transaction():
        # Session-level: survives the commit and is held until released below.
        conn.execute("SELECT pg_advisory_lock(%s)", (LOCK_KEY,))
    try:
        return _apply_locked(conn, files)
    finally:
        _release_lock(conn)


def _apply_locked(conn: psycopg.Connection, files: Sequence[tuple[str, bytes]]) -> list[str]:
    with conn.transaction():
        conn.execute(_CREATE_MIGRATIONS_TABLE)
        cur = conn.execute("SELECT version, checksum FROM schema_migrations")
        applied: dict[str, str] = dict(cur.fetchall())

    on_disk = {version: checksum(content) for version, content in files}
    changed = sorted(v for v, digest in on_disk.items() if v in applied and applied[v] != digest)
    if changed:
        raise MigrationError(f"applied migrations changed on disk: {', '.join(changed)}")
    missing = sorted(set(applied) - set(on_disk))
    if missing:
        logger.warning("applied migrations not found on disk: %s", ", ".join(missing))

    done: list[str] = []
    for version, content in files:
        if version in applied:
            continue
        logger.info("applying migration %s", version)
        with conn.transaction():
            conn.execute(content.decode("utf-8-sig"))  # no parameters: several statements allowed
            conn.execute(
                "INSERT INTO schema_migrations (version, checksum) VALUES (%s, %s)",
                (version, on_disk[version]),
            )
        done.append(version)
    return done


def _release_lock(conn: psycopg.Connection) -> None:
    """Release the advisory lock; if the connection broke, the lock already ended with the session."""
    if conn.closed:
        return
    try:
        if conn.info.transaction_status != TransactionStatus.IDLE:
            conn.rollback()
        with conn.transaction():
            conn.execute("SELECT pg_advisory_unlock(%s)", (LOCK_KEY,))
    except psycopg.Error:
        logger.warning("could not release the migration lock", exc_info=True)


def main() -> int:
    """CLI: apply pending migrations to the database from the settings, print what was applied."""
    from infra.postgres import connect

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    try:
        with connect() as conn:
            applied = apply_migrations(conn)
    except (MigrationError, psycopg.Error) as exc:
        print(f"migration failed: {exc}", file=sys.stderr)
        return 1
    for version in applied:
        print(f"applied {version}")
    if not applied:
        print("up to date")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
