"""The MCP server: the three tools of a ``ToolBackend``, all read-only."""

from __future__ import annotations

from collections.abc import Callable
from typing import TypeVar

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError as McpToolError
from mcp_types import ToolAnnotations

from agent.schemas import ContextSummary, PaymentSummary, ScoreResult
from agent.tools import TOOL_SPECS, ToolBackend, ToolError

_T = TypeVar("_T")
_DESCRIPTIONS = {spec["function"]["name"]: spec["function"]["description"] for spec in TOOL_SPECS}


def url_path(topic_prefix: str) -> str:
    """The path names the run, so that a server left over from another run cannot answer (404)."""
    return f"/{topic_prefix}/mcp"


def build_server(tools: ToolBackend) -> MCPServer:
    """Parameters and defaults are those of ``ToolBackend``; the client fills in card and cutoff."""
    server = MCPServer("slai-fraud-tools", log_level=None)  # None: __main__ sets up logging

    def tool(function: Callable[..., _T]) -> Callable[..., _T]:
        return server.tool(
            description=_DESCRIPTIONS[function.__name__], annotations=ToolAnnotations(read_only_hint=True)
        )(function)

    @tool
    def get_user_history(card_id: str, before_time: str, before_seq: int,
                         hours: int = 24) -> list[PaymentSummary]:
        return _answer(lambda: tools.get_user_history(card_id, before_time, before_seq, hours))

    @tool
    def get_location_context(card_id: str, before_time: str, before_seq: int,
                             hours: int = 1) -> list[ContextSummary]:
        return _answer(lambda: tools.get_location_context(card_id, before_time, before_seq, hours))

    @tool
    def score_transaction(event_id: str, card_id: str, before_time: str, before_seq: int) -> ScoreResult:
        return _answer(lambda: tools.score_transaction(event_id, card_id, before_time, before_seq))

    return server


def _answer(call: Callable[[], _T]) -> _T:
    """A refusal reaches the client with its text; any other exception without it."""
    try:
        return call()
    except ToolError as exc:
        raise McpToolError(str(exc)) from exc
