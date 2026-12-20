"""What the agent needs from an LLM, without choosing one yet.

The real client (university GPU platform or a local Ollama, both
OpenAI-compatible) is added once we know how to reach the server. It only has
to implement ``LLMClient.chat``. Until then:

- ``ScriptedLLM`` replays fixed replies, for tests;
- the agent runs without an LLM by using the fallback rule (``agent.fallback``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


class LLMError(Exception):
    """The LLM could not be reached, timed out, or sent something unusable."""


@dataclass(frozen=True)
class LLMToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class LLMReply:
    content: str | None = None                      # the final answer (JSON text)
    tool_calls: tuple[LLMToolCall, ...] = ()        # or: tools the LLM wants to run first


class LLMClient(Protocol):
    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        response_schema: dict[str, Any] | None,
    ) -> LLMReply:
        """One chat round. ``tools=None`` means no tool calls are allowed this round."""
        ...


@dataclass
class ScriptedLLM:
    """Returns the given replies in order and records what it was sent."""

    replies: list[LLMReply | Exception]
    calls: list[dict[str, Any]] = field(default_factory=list)

    def chat(self, messages, tools, response_schema) -> LLMReply:
        self.calls.append({"messages": [dict(m) for m in messages], "tools": tools})
        if not self.replies:
            raise LLMError("scripted LLM has no reply left")
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply
