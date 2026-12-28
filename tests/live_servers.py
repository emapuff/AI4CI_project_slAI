"""Throwaway PostgreSQL databases and Redpanda topics for tests; skips when the server is not running."""

from __future__ import annotations

import dataclasses
import secrets
from collections.abc import Iterator, Sequence
from contextlib import contextmanager

import psycopg
import pytest
from confluent_kafka import KafkaError, KafkaException
from confluent_kafka.admin import AdminClient, NewTopic
from psycopg import sql

from infra.migrate import apply_migrations
from infra.postgres import connect
from infra.settings import Settings, load_settings


@contextmanager
def temp_database() -> Iterator[Settings]:
    """Settings for a migrated throwaway database, dropped afterwards."""
    base = load_settings()
    if base.postgres_host == "localhost":  # Windows tries IPv6 first, which costs time on every connection
        base = dataclasses.replace(base, postgres_host="127.0.0.1")
    try:
        admin = connect(base, autocommit=True, connect_timeout=2)
    except psycopg.OperationalError as exc:
        pytest.skip(f"PostgreSQL not reachable: {exc}")
    settings = dataclasses.replace(base, postgres_db=f"slai_test_{secrets.token_hex(4)}")
    name = sql.Identifier(settings.postgres_db)
    with admin:
        admin.execute(sql.SQL("CREATE DATABASE {} TEMPLATE template0").format(name))
        try:
            with connect(settings) as conn:
                apply_migrations(conn)
            yield settings
        finally:
            admin.execute(sql.SQL("DROP DATABASE {} WITH (FORCE)").format(name))


@contextmanager
def temp_topics(names: Sequence[str]) -> Iterator[str]:
    """A prefix whose topics ``prefix + name`` exist; they and the prefix's consumer groups are deleted afterwards."""
    admin = AdminClient({"bootstrap.servers": load_settings().kafka_bootstrap_servers})
    try:
        admin.list_topics(timeout=3)
    except KafkaException as exc:
        pytest.skip(f"Redpanda not reachable: {exc}")
    prefix = f"test-loop-{secrets.token_hex(4)}."
    topics = [prefix + name for name in names]
    try:
        for created in admin.create_topics([NewTopic(t, 3, 1) for t in topics]).values():
            created.result(30)
        yield prefix
    finally:
        listed = admin.list_consumer_groups().result(30)
        groups = [g.group_id for g in listed.valid if g.group_id.startswith(prefix)]
        if groups:
            for deleted in admin.delete_consumer_groups(groups).values():
                try:
                    deleted.result(30)
                except KafkaException as exc:
                    # a killed member keeps its group "not empty" for up to 45 s
                    if exc.args[0].code() != KafkaError.NON_EMPTY_GROUP:
                        raise
        for deleted in admin.delete_topics(topics).values():
            deleted.result(30)
