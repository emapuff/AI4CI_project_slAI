"""The agent: one medium-band payment in, one validated decision out.

    decide(request)
      1. prefetch    card history + account context (tools), so most cases need
                     a single LLM call; a failed lookup is written as UNKNOWN
      2. describe    features + prefetched results -> text (agent.context)
      3. ask         system prompt + case + tool list -> LLM
      4. tools       if the LLM asks for tools: run them with the request's card
                     and cutoff, send the results back, ask again
                     (at most ``max_tool_rounds`` rounds)
      5. validate    parse the JSON answer into an AgentDecision; only ALLOW /
                     ALERT_USER with a non-empty reason pass
      6. fallback    on any failure (no LLM, error, invalid JSON, CANCEL, too
                     many tool rounds): the cost rule decides, source="fallback"

The LLM never touches the data. It can only ask; this code runs the tool.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable

from agent.context import describe_case, describe_context, describe_history, describe_score
from agent.fallback import cost_rule
from agent.llm import LLMClient, LLMError, LLMReply
from agent.prompt import FINAL_ANSWER_NUDGE, RESPONSE_SCHEMA, build_messages
from agent.schemas import AgentDecision, AgentRequest, ScoreResult, ToolCall
from agent.tools import TOOL_SPECS, ToolBackend, ToolError, run_tool


@dataclass(frozen=True)
class AgentConfig:
    history_hours: int = 24        # prefetched card history
    context_hours: int = 24        # prefetched account events
    max_items: int = 20            # newest items kept per list, to keep the prompt short
    max_tool_rounds: int = 1       # extra LLM rounds the LLM may spend on tools

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> "AgentConfig":
        d = d or {}
        return cls(**{k: int(d[k]) for k in cls.__dataclass_fields__ if k in d})


Fallback = Callable[[AgentRequest, dict[str, float] | None], tuple[str, str]]


class Agent:
    def __init__(
        self,
        llm: LLMClient | None,
        tools: ToolBackend,
        config: AgentConfig | None = None,
        costs: dict[str, float] | None = None,
        bands: dict[str, float] | None = None,
        fallback: Fallback = cost_rule,
    ) -> None:
        self.llm, self.tools = llm, tools
        self.config = config or AgentConfig()
        self.costs, self.bands, self.fallback = costs, bands, fallback

    # -- public ------------------------------------------------------------
    def decide(self, req: AgentRequest) -> AgentDecision:
        calls: list[ToolCall] = []
        history = self._call(calls, req, "get_user_history", {"hours": self.config.history_hours})
        context = self._call(calls, req, "get_location_context", {"hours": self.config.context_hours})
        case = describe_case(
            req,
            None if history is None else history[-self.config.max_items:],
            None if context is None else context[-self.config.max_items:],
            self.bands, self.config.history_hours, self.config.context_hours,
            None if history is None else len(history), None if context is None else len(context),
        )
        if self.llm is None:
            return self._fallback(req, case.unknowns, calls, "no LLM configured")
        try:
            answer = self._converse(req, build_messages(case.text, self.costs), calls)
            return self._parse(req, answer, case.unknowns, calls)
        except Exception as exc:  # a decision must always come out: any failure -> fallback
            return self._fallback(req, case.unknowns, calls, str(exc) or type(exc).__name__)

    # -- steps ---------------------------------------------------------------
    def _converse(self, req: AgentRequest, messages: list[dict[str, Any]], calls: list[ToolCall]) -> str:
        for round_no in range(self.config.max_tool_rounds + 1):
            last = round_no == self.config.max_tool_rounds
            reply: LLMReply = self.llm.chat(messages, None if last else TOOL_SPECS, RESPONSE_SCHEMA)
            if not reply.tool_calls:
                if not reply.content:
                    raise LLMError("empty answer")
                return reply.content
            if last:
                raise LLMError("asked for tools after the last tool round")
            messages.append({
                "role": "assistant",
                "content": reply.content,
                "tool_calls": [
                    {"id": c.id, "type": "function",
                     "function": {"name": c.name, "arguments": json.dumps(c.arguments)}}
                    for c in reply.tool_calls
                ],
            })
            for c in reply.tool_calls:
                result = self._call(calls, req, c.name, c.arguments)
                messages.append({"role": "tool", "tool_call_id": c.id,
                                 "content": _tool_text(c.name, result, calls[-1], self.config.max_items)})
            if round_no + 1 == self.config.max_tool_rounds:
                messages.append({"role": "user", "content": FINAL_ANSWER_NUDGE})
        raise LLMError("no answer")  # pragma: no cover - loop always returns or raises

    def _parse(self, req: AgentRequest, answer: str, case_unknowns: tuple[str, ...],
               calls: list[ToolCall]) -> AgentDecision:
        data = json.loads(_strip_fence(answer))
        if not isinstance(data, dict):
            raise ValueError("answer is not a JSON object")
        extra = set(data) - set(RESPONSE_SCHEMA["properties"])
        if extra:
            raise ValueError(f"unexpected fields in answer: {sorted(extra)}")
        action, reason = data.get("action"), data.get("reason")
        if not isinstance(action, str):
            raise ValueError("action must be a string")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("reason must be a non-empty string")
        llm_unknowns = data.get("unknowns", [])
        if not isinstance(llm_unknowns, list) or not all(isinstance(u, str) for u in llm_unknowns):
            raise ValueError("unknowns must be a list of strings")
        unknowns = list(case_unknowns) + [u for u in llm_unknowns if u not in case_unknowns]
        return AgentDecision(
            event_id=req.event_id,
            action=action.strip().upper(),  # type: ignore[arg-type]
            reason=reason.strip(),
            source="agent",
            unknowns=tuple(unknowns),
            tool_calls=tuple(calls),
        )

    def _fallback(self, req: AgentRequest, unknowns: tuple[str, ...], calls: list[ToolCall],
                  why: str) -> AgentDecision:
        action, reason = self.fallback(req, self.costs)
        return AgentDecision(req.event_id, action, f"{reason} (fallback: {why})",  # type: ignore[arg-type]
                             source="fallback", unknowns=unknowns, tool_calls=tuple(calls))

    def _call(self, calls: list[ToolCall], req: AgentRequest, name: str, arguments: dict[str, Any]) -> Any:
        """Run a tool; record it; return None if it failed."""
        args = dict(arguments) if isinstance(arguments, dict) else {}
        try:
            result = run_tool(self.tools, name, args, req.card_id, req.score_time, req.ingest_seq)
        except ToolError as exc:
            calls.append(ToolCall(name, args, ok=False, error=str(exc)))
            return None
        except Exception as exc:  # backend down (e.g. MCP server unreachable): treat as unknown
            calls.append(ToolCall(name, args, ok=False, error=f"{type(exc).__name__}: {exc}"))
            return None
        calls.append(ToolCall(name, args, ok=True))
        return result


def _tool_text(name: str, result: Any, call: ToolCall, max_items: int) -> str:
    if not call.ok:
        return f"Tool error: {call.error}. Treat this information as UNKNOWN."
    if isinstance(result, list):
        note = f" (newest {max_items} of {len(result)})" if len(result) > max_items else ""
        result = result[-max_items:]
        if name == "get_user_history":
            return f"Earlier payments of this card{note}:\n" + describe_history(result)
        if name == "get_location_context":
            return f"Account events{note}:\n" + describe_context(result)
    if isinstance(result, ScoreResult):
        return describe_score(result)
    return str(result)


def _strip_fence(text: str) -> str:
    """Small models often wrap JSON in ```json ... ```; accept that."""
    t = text.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1] if "\n" in t else ""
        t = t.rsplit("```", 1)[0]
    return t.strip()

