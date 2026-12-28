"""``agent.tools.ToolBackend`` over MCP, for the agent.

A refusal of a tool is an ``agent.tools.ToolError``, which the agent tells the
LLM. A dead or crashing server is not: ``agent.loop`` would turn any
``Exception`` into "UNKNOWN" and decide anyway, so the decision would depend on
the crash. The client retries, then raises :class:`ToolsUnavailable`.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from typing import Any, TypeVar

import httpx2
from mcp import Client
from mcp.client.streamable_http import streamable_http_client

from agent.schemas import ContextSummary, PaymentSummary, ScoreResult
from agent.tools import ToolError

logger = logging.getLogger(__name__)

_RETRY_PAUSE_SECONDS = 0.5
_READ_TIMEOUT_SECONDS = 30.0
_HINT = "is the MCP server of this run running? close the windows of older runs"

_T = TypeVar("_T")


class ToolsUnavailable(BaseException):
    """The MCP server gave no answer. A ``BaseException``, so that it passes through ``Agent``."""


class McpTools:
    """One connection per call: nothing to reconnect after a restart of the server."""

    def __init__(self, url: str, retry_seconds: float = 60.0) -> None:
        self.url, self.retry_seconds = url, retry_seconds
        logging.getLogger("httpx2").setLevel(logging.WARNING)  # it logs every request

    def get_user_history(self, card_id: str, before_time: str, before_seq: int,
                         hours: int = 24) -> list[PaymentSummary]:
        return self._call("get_user_history", lambda out: [PaymentSummary(**item) for item in out["result"]],
                          card_id=card_id, before_time=before_time, before_seq=before_seq, hours=hours)

    def get_location_context(self, card_id: str, before_time: str, before_seq: int,
                             hours: int = 1) -> list[ContextSummary]:
        return self._call("get_location_context", lambda out: [ContextSummary(**item) for item in out["result"]],
                          card_id=card_id, before_time=before_time, before_seq=before_seq, hours=hours)

    def score_transaction(self, event_id: str, card_id: str, before_time: str, before_seq: int) -> ScoreResult:
        # The LLM chooses this text. A lone surrogate fails inside the MCP client, which would
        # look like a dead server; no id of ours has a non-ASCII character.
        if not event_id.isascii():
            raise ToolError(f"no payment {event_id!r} known at decision time")
        return self._call("score_transaction", lambda out: ScoreResult(**out), event_id=event_id,
                          card_id=card_id, before_time=before_time, before_seq=before_seq)

    def _call(self, name: str, parse: Callable[[Any], _T], **arguments: Any) -> _T:
        """The parsed result of one tool call, retried for ``retry_seconds``.

        Only "no payment ..." is a refusal. A server of another code version (other parameters
        or fields) is as unusable as a dead one, and must not turn into "UNKNOWN" either.
        """
        deadline = time.monotonic() + self.retry_seconds
        warned = False
        while True:
            try:
                result = asyncio.run(self._call_once(name, arguments))
                if not result.is_error:
                    return parse(result.structured_content)
                text = " ".join(getattr(block, "text", "") for block in result.content)
                prefix = f"Error executing tool {name}: "
                if text.startswith(prefix + "no payment "):
                    raise ToolError(text[len(prefix):])
                failure = f"{text} (see the log of the MCP server)"
            except ToolError:
                raise
            except Exception as exc:  # no server, a timeout, an answer that does not parse
                while isinstance(exc, BaseExceptionGroup):
                    exc = exc.exceptions[0]
                failure = f"{type(exc).__name__}: {exc}"
            if not warned:
                logger.warning("%s via %s failed, retrying for %g s: %s",
                               name, self.url, self.retry_seconds, failure)
                warned = True
            left = deadline - time.monotonic()
            if left <= 0:
                raise ToolsUnavailable(
                    f"{name} via {self.url} failed for {self.retry_seconds:g} s: {failure}; {_HINT}")
            time.sleep(min(_RETRY_PAUSE_SECONDS, left))

    async def _call_once(self, name: str, arguments: dict[str, Any]) -> Any:
        # trust_env=False: a system proxy must not see 127.0.0.1.
        async with httpx2.AsyncClient(trust_env=False, timeout=_READ_TIMEOUT_SECONDS) as http:
            transport = streamable_http_client(self.url, http_client=http)
            async with Client(transport, read_timeout_seconds=_READ_TIMEOUT_SECONDS) as client:
                return await client.call_tool(name, arguments)
