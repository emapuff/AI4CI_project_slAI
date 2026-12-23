"""Command line: ``python -m mcp_server --topic-prefix P [--port 8801]``. The database is that of POSTGRES_DB."""

from __future__ import annotations

import argparse
import logging
import socket
import sys
from collections.abc import Sequence

import psycopg

from infra.postgres import server_info
from infra.settings import load_settings
from mcp_server.server import build_server, url_path
from mcp_server.tools import PostgresTools
from ml.score import Scorer

HOST = "127.0.0.1"  # no login: this computer only


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m mcp_server", description=__doc__)
    parser.add_argument("--topic-prefix", required=True, help="the run's name with a dot, e.g. demo1.")
    parser.add_argument("--port", type=int, default=8801)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        settings = load_settings()
        database = server_info(settings)["database"]  # a wrong setting fails here, not in the first call
        server = build_server(PostgresTools(settings, Scorer.load()))
    except (psycopg.Error, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    try:
        socket.create_server((HOST, args.port)).close()  # server.run would only exit with code 3
    except OSError as exc:
        print(f"error: port {args.port} is not free ({exc}): is the MCP server of this run running?"
              " close the windows of older runs", file=sys.stderr)
        return 1
    path = url_path(args.topic_prefix)
    logging.getLogger(__name__).info("database %s, serving http://%s:%d%s", database, HOST, args.port, path)
    server.run("streamable-http", host=HOST, port=args.port, streamable_http_path=path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
