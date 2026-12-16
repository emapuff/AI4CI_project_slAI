"""Ingestion service (T07/T08): validate, deduplicate and normalize the simulator streams,
then route them to PostgreSQL, the Parquet lake, the validated topics and the dead-letter queue.

Shared types live in :mod:`ingestion.contracts`.
"""
