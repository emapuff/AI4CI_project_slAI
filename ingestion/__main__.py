"""Command line: ``python -m ingestion load|run|publish``."""

from __future__ import annotations

import argparse
import logging
import signal
import sys
import time
from collections.abc import Callable, Sequence
from contextlib import ExitStack, contextmanager
from datetime import timedelta
from typing import Any

from ingestion.contracts import STREAMS, BatchStats

logger = logging.getLogger("ingestion")

LOAD_CHUNK = 5_000
RUN_BATCH = 500
DEDUP_RETENTION = timedelta(hours=72)


def format_totals(totals: BatchStats) -> str:
    rejected = ", ".join(f"{k}={v}" for k, v in sorted(totals.rejected.items())) or "none"
    return (
        f"received={totals.received} accepted={totals.accepted} "
        f"duplicates={totals.duplicates} rejected={totals.rejected_total} ({rejected})"
    )


def load_loop(source: Any, pipeline: Any, *, chunk: int = LOAD_CHUNK) -> None:
    """Feed a finite source through the pipeline in chunks, then checkpoint."""
    while True:
        messages = source.poll(chunk, 0.0)
        if not messages:
            break
        pipeline.process(messages)
    pipeline.checkpoint()
    source.commit()


def run_loop(
    source: Any,
    pipeline: Any,
    *,
    should_stop: Callable[[], bool],
    checkpoint_seconds: float = 10.0,
    stop_when_idle: float | None = None,
    batch_size: int = RUN_BATCH,
    poll_timeout: float = 1.0,
    clock: Callable[[], float] = time.monotonic,
) -> None:
    """Poll -> process until stopped or idle. Commit only after process() + checkpoint()."""
    last_checkpoint = last_message = clock()
    dirty = False
    while not should_stop():
        messages = source.poll(batch_size, poll_timeout)
        if messages:
            pipeline.process(messages)
            dirty = True
            last_message = clock()
        elif (
            stop_when_idle is not None
            and not getattr(source, "has_pending", False)
            and clock() - last_message >= stop_when_idle
        ):
            break
        if dirty and clock() - last_checkpoint >= checkpoint_seconds:
            pipeline.checkpoint()
            source.commit()
            logger.info("checkpoint: %s", format_totals(pipeline.totals))
            dirty = False
            last_checkpoint = clock()
    pipeline.checkpoint()
    source.commit()
    logger.info("stopped: %s", format_totals(pipeline.totals))


@contextmanager
def stop_flag():
    """Yield a callable that turns True after SIGINT/SIGTERM.

    The first signal only sets the flag and restores the default handler for that
    signal, so a second Ctrl+C interrupts a stuck sink instead of being swallowed.
    """
    state = {"stop": False}

    def handler(signum: int, frame: Any) -> None:
        state["stop"] = True
        default = signal.default_int_handler if signum == signal.SIGINT else signal.SIG_DFL
        signal.signal(signum, default)

    previous = {}
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            previous[sig] = signal.signal(sig, handler)
        except (ValueError, OSError):  # not the main thread
            pass
    try:
        yield lambda: state["stop"]
    finally:
        for sig, old in previous.items():
            signal.signal(sig, old)


def _use_topics(args: argparse.Namespace, *, topics_default: bool) -> bool:
    return (not args.no_topics) if topics_default else bool(args.topics)


def check_topics(args: argparse.Namespace, *, raw: bool, validated: bool) -> None:
    """Fail fast when needed topics are missing (the broker would auto-create them with 1 partition)."""
    from infra.settings import load_settings
    from ingestion.contracts import VALIDATED_TOPIC
    from ingestion.sinks.kafka import require_topics

    needed = []
    if raw:
        needed += [args.topic_prefix + s for s in STREAMS]
    if validated:
        needed.append(args.topic_prefix + VALIDATED_TOPIC)
    if needed:
        require_topics(load_settings().kafka_bootstrap_servers, needed)


def build_pipeline(
    args: argparse.Namespace,
    *,
    topics_default: bool,
    should_stop: Callable[[], bool] | None = None,
) -> tuple[Any, Any, Any]:
    """Build (pipeline, memory_dead_letter_sink or None, validated_topic_sink or None).

    Anything opened before a failure is closed again before the error propagates.
    """
    with ExitStack() as stack:
        result = _build_pipeline(args, topics_default, should_stop, stack)
        stack.pop_all()  # success: the pipeline owns the sinks now
    return result


def _quiet(close: Callable[[], None]) -> Callable[[], None]:
    """Wrap a cleanup so it cannot mask the error that triggered it."""

    def run() -> None:
        try:
            close()
        except Exception:
            logger.exception("error while cleaning up after a failed start")

    return run


def _build_pipeline(
    args: argparse.Namespace, topics_default: bool, should_stop: Callable[[], bool] | None, stack: ExitStack
) -> tuple[Any, Any, Any]:
    from infra.settings import load_settings
    from ingestion.dedup import Deduplicator
    from ingestion.pipeline import LABEL_RETENTION, IngestionPipeline

    settings = load_settings()
    use_topics = _use_topics(args, topics_default=topics_default)
    use_postgres = not args.no_postgres
    event_sinks: list[Any] = []
    memory_dlq = None
    dedup = Deduplicator(retention=DEDUP_RETENTION)
    label_dedup = Deduplicator(retention=LABEL_RETENTION)
    known_transactions = None  # default: the transactions this process has seen

    if use_postgres:
        from infra.migrate import apply_migrations
        from infra.postgres import connect
        from ingestion.sinks.postgres import (
            PostgresDeadLetterSink,
            PostgresEventSink,
            load_labels,
            load_recent_events,
        )

        with connect(settings) as conn:
            applied = apply_migrations(conn)
            if applied:
                logger.info("applied migrations: %s", ", ".join(applied))
            dedup.seed(load_recent_events(conn, DEDUP_RETENTION))
            label_dedup.seed(load_labels(conn))
        logger.info("already stored: %d recent events, %d labels", len(dedup), len(label_dedup))
        event_sink = PostgresEventSink(settings)
        known_transactions = event_sink.known_transactions
        stack.callback(_quiet(event_sink.close))
        event_sinks.append(event_sink)
        dlq = PostgresDeadLetterSink(settings)
        stack.callback(_quiet(dlq.close))
    else:
        from ingestion.sinks.memory import MemoryDeadLetterSink

        dlq = memory_dlq = MemoryDeadLetterSink()
        if use_topics:
            logger.warning(
                "validated topics without PostgreSQL: decisions written later need the "
                "transactions_raw rows in PostgreSQL (foreign key)"
            )
    if not args.no_parquet:
        from ingestion.sinks.parquet import ParquetEventSink

        parquet_sink = ParquetEventSink(args.lake_uri)
        stack.callback(_quiet(parquet_sink.close))
        event_sinks.append(parquet_sink)
    topic_sink = None
    if use_topics:
        from ingestion.sinks.kafka import ValidatedTopicSink

        topic_sink = ValidatedTopicSink(
            settings.kafka_bootstrap_servers, topic_prefix=args.topic_prefix, should_stop=should_stop
        )
        stack.callback(_quiet(topic_sink.close))
        event_sinks.append(topic_sink)

    pipeline = IngestionPipeline(
        event_sinks,
        dlq,
        deduplicator=dedup,
        label_deduplicator=label_dedup,
        known_transactions=known_transactions,
    )
    return pipeline, memory_dlq, topic_sink


def cmd_load(args: argparse.Namespace) -> int:
    from ingestion.sources import JsonlSource

    source = JsonlSource(args.paths)  # fails fast on missing paths
    with ExitStack() as stack:
        stack.callback(source.close)
        check_topics(args, raw=False, validated=_use_topics(args, topics_default=False))
        pipeline, memory_dlq, _ = build_pipeline(args, topics_default=False)
        stack.callback(pipeline.close)
        load_loop(source, pipeline)
    print(f"load: {format_totals(pipeline.totals)}")
    if memory_dlq is not None:
        print(f"dead letters (memory, not stored): {len(memory_dlq.rejections)}")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    from infra.settings import load_settings
    from ingestion.order_checkpoint import OrderCheckpointError, PostgresOrderCheckpoint
    from ingestion.sources import KafkaSource

    if args.no_postgres:
        raise OrderCheckpointError("Kafka run requires PostgreSQL for durable sequence checkpoints")
    check_topics(args, raw=True, validated=_use_topics(args, topics_default=True))
    with ExitStack() as stack:
        should_stop = stack.enter_context(stop_flag())
        pipeline, memory_dlq, _ = build_pipeline(args, topics_default=True, should_stop=should_stop)
        stack.callback(pipeline.close)  # runs last: the source is closed first
        settings = load_settings()
        checkpoint_store = PostgresOrderCheckpoint(
            settings, args.topic_prefix, args.group_id, resume=args.resume
        )
        stack.callback(checkpoint_store.close)
        source = KafkaSource(
            settings.kafka_bootstrap_servers,
            topic_prefix=args.topic_prefix,
            group_id=args.group_id,
            checkpoint_store=checkpoint_store,
            max_reorder_buffer=args.max_reorder_buffer,
            sequence_gap_timeout=args.sequence_gap_timeout,
        )
        stack.callback(source.close)
        run_loop(
            source,
            pipeline,
            should_stop=should_stop,
            checkpoint_seconds=args.checkpoint_seconds,
            stop_when_idle=args.stop_when_idle,
            poll_timeout=args.poll_seconds,
        )
    print(f"run: {format_totals(pipeline.totals)}")
    if memory_dlq is not None:
        print(f"dead letters (memory, not stored): {len(memory_dlq.rejections)}")
    return 0


def cmd_publish(args: argparse.Namespace) -> int:
    from infra.settings import load_settings
    from ingestion.publish import publish_jsonl
    from ingestion.sources import JsonlSource

    JsonlSource(args.paths).close()  # fails fast on missing paths
    check_topics(args, raw=True, validated=False)
    with stop_flag() as should_stop:
        counts = publish_jsonl(
            args.paths,
            load_settings().kafka_bootstrap_servers,
            topic_prefix=args.topic_prefix,
            should_stop=should_stop,
        )
    for topic, n in sorted(counts.items()):
        print(f"published {n} messages to {topic}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m ingestion", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--no-postgres", action="store_true", help="skip PostgreSQL (DLQ kept in memory)")
        p.add_argument("--no-parquet", action="store_true", help="skip the Parquet lake")
        p.add_argument("--no-topics", action="store_true", help="do not publish validated topics")
        p.add_argument("--topics", action="store_true", help="publish validated topics (load only)")
        p.add_argument("--lake-uri", default=None)
        p.add_argument("--topic-prefix", default="")

    load = sub.add_parser("load", help="ingest simulator JSONL files or directories (events and labels)")
    load.add_argument("paths", nargs="+")
    common(load)
    load.set_defaults(func=cmd_load)

    run = sub.add_parser("run", help="consume the raw Kafka topics")
    run.add_argument("--checkpoint-seconds", type=float, default=10.0)
    run.add_argument("--stop-when-idle", type=float, default=None, metavar="SECONDS")
    run.add_argument("--poll-seconds", type=float, default=1.0, metavar="SECONDS")
    run.add_argument("--group-id", default="slai-ingestion")
    run.add_argument("--resume", action="store_true", help="resume the checkpointed simulation run")
    run.add_argument("--max-reorder-buffer", type=int, default=10_000)
    run.add_argument("--sequence-gap-timeout", type=float, default=30.0, metavar="SECONDS")
    common(run)
    run.set_defaults(func=cmd_run)

    publish = sub.add_parser("publish", help="replay simulator JSONL into the raw Kafka topics")
    publish.add_argument("paths", nargs="+")
    publish.add_argument("--topic-prefix", default="")
    publish.set_defaults(func=cmd_publish)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    from ingestion.sinks.kafka import Interrupted, MissingTopicsError
    from ingestion.order_checkpoint import OrderCheckpointError
    from ingestion.sources import SequenceOrderError

    try:
        return args.func(args)
    except (
        FileNotFoundError,
        MissingTopicsError,
        Interrupted,
        OrderCheckpointError,
        SequenceOrderError,
        ValueError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
