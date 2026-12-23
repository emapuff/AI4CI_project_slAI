"""Command line: ``python -m routing run|latency``."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path


def cmd_run(args: argparse.Namespace) -> int:
    from infra.settings import load_settings
    from ingestion.__main__ import stop_flag
    from routing.service import open_service

    with (
        stop_flag() as should_stop,
        open_service(
            load_settings(), topic_prefix=args.topic_prefix, group_id=args.group_id, should_stop=should_stop
        ) as service,
    ):
        service.run(stop_when_idle=args.stop_when_idle)
    print(f"run: {service.summary()}")
    return 0


def cmd_latency(args: argparse.Namespace) -> int:
    from routing.latency import measure

    report = json.dumps(measure(args.input), indent=2)
    print(report)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(report + "\n", encoding="utf-8")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m routing", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="route the payments of events.validated")
    run.add_argument("--topic-prefix", default="")
    run.add_argument("--group-id", default="slai-router")
    run.add_argument("--stop-when-idle", type=float, default=None, metavar="SECONDS")
    run.set_defaults(func=cmd_run)

    latency = sub.add_parser("latency", help="measure the latency of the router on a stored simulator run")
    latency.add_argument("--input", default="out_week3_24h", help="directory with the simulator output")
    latency.add_argument("--output", default=None, help="also write the JSON report to this file")
    latency.set_defaults(func=cmd_latency)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    from ingestion.sinks.kafka import Interrupted, MissingTopicsError
    from routing.service import RoutingError

    try:
        return args.func(args)
    except (FileNotFoundError, MissingTopicsError, Interrupted, RoutingError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
