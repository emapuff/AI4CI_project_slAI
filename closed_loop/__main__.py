"""Command line: ``python -m closed_loop simulate|work``. The database is that of POSTGRES_DB."""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence

import psycopg
from confluent_kafka import KafkaException, Producer

from closed_loop.worker import WorkerError
from infra.settings import load_settings
from ingestion.__main__ import stop_flag
from ingestion.sinks.kafka import Interrupted, MissingTopicsError, require_topics
from mcp_server.client import ToolsUnavailable

logger = logging.getLogger("closed_loop")


def cmd_simulate(args: argparse.Namespace) -> int:
    from closed_loop.api import create_app, serve
    from closed_loop.decisions import DecisionBook
    from closed_loop.simulate import LiveSimulation, require_new_run
    from closed_loop.user_feedback import UserFeedbackSimulator
    from infra.migrate import apply_migrations
    from infra.postgres import connect
    from ingestion.contracts import STREAMS
    from simulator.context_stream import generate as context_generate
    from simulator.engine import SimulationEngine
    from simulator.profiles import load_yaml
    from simulator.scenarios import build_handlers

    settings = load_settings()
    servers = settings.kafka_bootstrap_servers
    cfg = load_yaml(args.config)
    if args.minutes is not None:
        cfg["engine"]["duration_hours"] = args.minutes / 60
    require_topics(servers, [args.topic_prefix + stream for stream in STREAMS])
    with connect(settings) as connection:
        apply_migrations(connection)
    # Autocommit: the DecisionBook must see the router's rows and keep each of its own.
    with stop_flag() as should_stop, connect(settings, autocommit=True) as connection:
        require_new_run(settings, connection, args.topic_prefix)
        engine = SimulationEngine.from_config(
            cfg,
            scenarios=build_handlers(cfg["fraud_scenarios"]),
            context_generator=context_generate,
            output_dir=args.output,
        )
        user_feedback = UserFeedbackSimulator.from_config(
            cfg, seed=int((cfg.get("engine") or {}).get("seed", 42))
        )
        producer = Producer(
            {"bootstrap.servers": servers, "enable.idempotence": True, "broker.address.family": "v4"}
        )
        book = DecisionBook(connection, args.topic_prefix)
        with serve(create_app(book), args.port) as port:
            logger.info("action API on http://127.0.0.1:%d (try it at /docs)", port)
            simulation = LiveSimulation(
                engine, book, producer, topic_prefix=args.topic_prefix, should_stop=should_stop,
                user_feedback=user_feedback,
            )
            paths = simulation.run()
    print(f"simulate: {simulation.summary()}")
    print("written: " + ", ".join(str(path) for path in paths.values()))
    return 0


def cmd_work(args: argparse.Namespace) -> int:
    from agent.openai_client import client_from_config
    from agent.replay import CONFIG, build_agent
    from closed_loop.worker import Worker, assigned_consumer
    from mcp_server.client import McpTools
    from ml.score import Scorer
    from routing.router import AGENT_REQUESTS_TOPIC, USER_ALERTS_TOPIC
    from simulator.profiles import load_yaml

    settings = load_settings()
    require_topics(
        settings.kafka_bootstrap_servers,
        [args.topic_prefix + queue for queue in (USER_ALERTS_TOPIC, AGENT_REQUESTS_TOPIC)],
    )
    llm = None
    if not args.no_llm:
        llm = client_from_config((load_yaml(CONFIG).get("agent") or {}).get("llm"))
        if llm is None:
            raise ValueError(
                "no LLM is configured (agent.llm in config/simulator.yaml); "
                "run with --no-llm to decide with the cost rule"
            )
        if not llm.settings.api_key:
            logger.warning("no API key: fine for a local model, a remote one will refuse every call")
    scorer = Scorer.load()
    # The prefix is part of the address, so that a server left over from another run cannot answer.
    tools = McpTools(f"{args.mcp_url.rstrip('/')}/{args.topic_prefix}/mcp")
    agent = build_agent(tools, scorer, llm)
    consumer = assigned_consumer(settings, args.topic_prefix)
    try:
        with stop_flag() as should_stop:
            logger.info("working on the queues of %s", args.topic_prefix)
            Worker(
                consumer,
                agent,
                args.api_url,
                topic_prefix=args.topic_prefix,
                model_version=int(scorer.meta["version"]),
                should_stop=should_stop,
            ).run()
    finally:
        consumer.close()
    print("work: stopped")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m closed_loop", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    # Required, so that nobody publishes to the shared topics by accident.
    prefix = argparse.ArgumentParser(add_help=False)
    prefix.add_argument("--topic-prefix", required=True)

    simulate = sub.add_parser("simulate", parents=[prefix], help="run the simulator live, with the action API")
    simulate.add_argument("--config", default="config/simulator.yaml")
    simulate.add_argument("--minutes", type=float, default=None, help="simulated; overrides engine.duration_hours")
    simulate.add_argument("--output", default="out_live", help="directory for the simulator output")
    simulate.add_argument("--port", type=int, default=8800, help="port of the action API")
    simulate.set_defaults(func=cmd_simulate)

    work = sub.add_parser("work", parents=[prefix], help="decide what is on the router's two queues")
    work.add_argument("--no-llm", action="store_true", help="decide with the cost rule")
    work.add_argument("--api-url", default="http://127.0.0.1:8800")
    work.add_argument("--mcp-url", default="http://127.0.0.1:8801", help="the run's path is added to it")
    work.set_defaults(func=cmd_work)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    from closed_loop.simulate import LoopError

    try:
        return args.func(args)
    except (
        OSError,  # also a missing file and a taken port
        ValueError,
        MissingTopicsError,
        Interrupted,
        LoopError,
        WorkerError,
        ToolsUnavailable,
        KafkaException,
        psycopg.Error,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
