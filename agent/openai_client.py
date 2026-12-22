"""LLM client for any OpenAI-compatible chat endpoint.

Works with the university GPU platform, a local Ollama (http://localhost:11434/v1),
vLLM or llama.cpp: they all speak ``POST {base_url}/chat/completions``.

Settings come from ``config/simulator.yaml`` (``agent.llm``) and, winning over
it, from environment variables or the git-ignored ``.env`` file:

    SLAI_LLM_BASE_URL   overrides agent.llm.base_url
    SLAI_LLM_MODEL      overrides agent.llm.model (``python -m agent models`` lists the ids)
    LLMHUB_API_KEY      the key (variable named by agent.llm.api_key_env); only ever
                        in the environment or .env, never in git or in the yaml

The key is sent as ``Authorization: Bearer ...`` and never printed: it is kept
out of ``repr`` and removed from error messages.

Standard library only (urllib), so no extra package is needed.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping
from urllib.parse import urlparse

from agent.llm import LLMError, LLMReply, LLMToolCall

REPO = Path(__file__).resolve().parents[1]

RETRY_STATUS = {408, 429, 500, 502, 503, 504}   # worth another try; 400/401/403/404 are not
RESPONSE_FORMATS = ("json_schema", "json_object", "none")
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class LLMSettings:
    base_url: str
    model: str
    api_key: str | None = field(default=None, repr=False)   # never shown
    timeout_s: float = 120.0
    temperature: float = 0.0
    max_tokens: int = 4096            # reasoning models think first; leave room
    response_format: str = "json_schema"
    max_retries: int = 2
    allow_insecure_http: bool = False
    extra_body: dict[str, Any] = field(default_factory=dict)   # e.g. {"reasoning_effort": "low"}

    def __post_init__(self) -> None:
        if self.response_format not in RESPONSE_FORMATS:
            raise ValueError(f"response_format must be one of {RESPONSE_FORMATS}")
        url = urlparse(self.base_url)
        if url.scheme not in ("http", "https") or not url.hostname:
            raise ValueError(f"base_url is not a URL: {self.base_url!r}")
        if url.scheme == "http" and url.hostname not in LOCAL_HOSTS and not self.allow_insecure_http:
            raise ValueError("base_url uses http:// to a remote host, which would send the API key "
                             "unencrypted; use https:// (or set allow_insecure_http: true if the "
                             "platform really has no https)")


def load_llm_settings(cfg: Mapping[str, Any] | None, env: Mapping[str, str] | None = None) -> LLMSettings | None:
    """Settings from the yaml ``agent.llm`` section plus the environment.

    Returns None when no endpoint is configured (then the agent uses the
    fallback rule).
    """
    cfg = dict(cfg or {})
    if env is None:
        _load_dotenv()
        env = os.environ
    base_url = (env.get("SLAI_LLM_BASE_URL") or cfg.get("base_url") or "").strip()
    model = (env.get("SLAI_LLM_MODEL") or cfg.get("model") or "").strip()
    if not base_url or not model:
        return None
    key_var = cfg.get("api_key_env") or "SLAI_LLM_API_KEY"
    return LLMSettings(
        base_url=base_url.rstrip("/"),
        model=model,
        api_key=(env.get(key_var) or "").strip() or None,
        timeout_s=float(cfg.get("timeout_s", 120)),
        temperature=float(cfg.get("temperature", 0.0)),
        max_tokens=int(cfg.get("max_tokens", 4096)),
        response_format=str(cfg.get("response_format", "json_schema")),
        max_retries=int(cfg.get("max_retries", 2)),
        allow_insecure_http=bool(cfg.get("allow_insecure_http", False)),
        extra_body=dict(cfg.get("extra_body") or {}),
    )


def _load_dotenv() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:  # python-dotenv is in requirements.txt; without it, use real env vars
        return
    load_dotenv(REPO / ".env", override=False)


Opener = Callable[..., Any]


class OpenAICompatibleLLM:
    """``LLMClient`` for ``POST {base_url}/chat/completions``."""

    def __init__(self, settings: LLMSettings, opener: Opener = urllib.request.urlopen,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        self.settings = settings
        self._open, self._sleep = opener, sleep
        self._format = settings.response_format   # downgraded to "none" if the server rejects it
        self.calls = 0
        self.seconds = 0.0
        self._lock = threading.Lock()   # replay --workers shares one client between threads

    def __repr__(self) -> str:
        return f"OpenAICompatibleLLM(model={self.settings.model!r}, base_url={self.settings.base_url!r})"

    # -- LLMClient ---------------------------------------------------------
    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None,
             response_schema: dict[str, Any] | None) -> LLMReply:
        payload = self._payload(messages, tools, response_schema)
        try:
            data = self._post("/chat/completions", payload)
        except _HTTPStatus as exc:
            if exc.status == 400 and "response_format" in payload:
                # Some servers reject response_format (or json_schema): retry once
                # without it and stop sending it. The prompt still asks for JSON.
                self._format = "none"
                payload.pop("response_format")
                data = self._post("/chat/completions", payload)
            else:
                raise LLMError(str(exc)) from None
        return parse_reply(data)

    # -- extras for the CLI ------------------------------------------------
    def list_models(self) -> list[str]:
        data = self._post("/models", None)
        return sorted(str(m.get("id")) for m in data.get("data", []) if isinstance(m, dict))

    # -- internals ---------------------------------------------------------
    def _payload(self, messages, tools, response_schema) -> dict[str, Any]:
        s = self.settings
        payload: dict[str, Any] = {
            **s.extra_body,
            "model": s.model,
            "messages": messages,
            "temperature": s.temperature,
            "max_tokens": s.max_tokens,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        elif response_schema and self._format == "json_schema":
            # Only when no tools are offered: forcing JSON would stop tool calls.
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "agent_decision", "schema": response_schema, "strict": False},
            }
        elif response_schema and self._format == "json_object":
            payload["response_format"] = {"type": "json_object"}
        return payload

    def _post(self, path: str, payload: dict[str, Any] | None) -> dict[str, Any]:
        s = self.settings
        headers = {"Accept": "application/json", "User-Agent": "slai-agent"}
        if s.api_key:
            headers["Authorization"] = f"Bearer {s.api_key}"
        body = None
        if payload is not None:
            body = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        last: Exception | None = None
        for attempt in range(s.max_retries + 1):
            if attempt:
                self._sleep(min(2.0 ** (attempt - 1), 8.0))
            req = urllib.request.Request(s.base_url + path, data=body, headers=headers,
                                         method="POST" if body is not None else "GET")
            start = time.perf_counter()
            try:
                with self._open(req, timeout=s.timeout_s) as resp:
                    raw = resp.read()
            except urllib.error.HTTPError as exc:
                detail = self._redact(_read_body(exc))
                last = _HTTPStatus(exc.code, f"HTTP {exc.code} from {path}: {detail}")
                if exc.code in RETRY_STATUS:
                    continue
                raise last from None
            except (OSError, ValueError) as exc:   # URLError, timeout, connection reset
                last = LLMError(f"cannot reach {s.base_url}: {self._redact(str(exc))}")
                continue
            finally:
                with self._lock:
                    self.seconds += time.perf_counter() - start
            with self._lock:
                self.calls += 1
            try:
                return json.loads(raw)
            except ValueError:
                raise LLMError(f"{path} did not return JSON: {self._redact(raw[:200].decode('utf-8', 'replace'))}") from None
        if isinstance(last, _HTTPStatus):
            raise LLMError(str(last)) from None
        raise last or LLMError("request failed")

    def _redact(self, text: str) -> str:
        key = self.settings.api_key
        return text.replace(key, "***") if key else text


class _HTTPStatus(LLMError):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


def _read_body(exc: urllib.error.HTTPError) -> str:
    try:
        return exc.read()[:300].decode("utf-8", "replace")
    except Exception:
        return ""


def parse_reply(data: dict[str, Any]) -> LLMReply:
    """OpenAI chat-completions JSON -> LLMReply."""
    try:
        choice = data["choices"][0]
        message = choice["message"]
    except (KeyError, IndexError, TypeError):
        raise LLMError(f"unexpected response: {str(data)[:200]}") from None

    content = message.get("content")
    if isinstance(content, list):   # some servers send content parts
        content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
    if isinstance(content, str):
        content = _THINK.sub("", content).strip() or None   # drop <think> blocks of reasoning models

    calls = []
    for i, tc in enumerate(message.get("tool_calls") or []):
        fn = tc.get("function") or {}
        args = fn.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args) if args.strip() else {}
            except ValueError:
                raise LLMError(f"tool call {fn.get('name')!r} has invalid JSON arguments") from None
        if not isinstance(args, dict):
            raise LLMError(f"tool call {fn.get('name')!r} arguments are not an object")
        calls.append(LLMToolCall(id=str(tc.get("id") or f"call_{i}"), name=str(fn.get("name")), arguments=args))

    if not calls and choice.get("finish_reason") == "length":
        raise LLMError("answer cut off at max_tokens; raise agent.llm.max_tokens")
    return LLMReply(content=content, tool_calls=tuple(calls))


def client_from_config(cfg_llm: Mapping[str, Any] | None,
                       env: Mapping[str, str] | None = None) -> OpenAICompatibleLLM | None:
    settings = load_llm_settings(cfg_llm, env)
    return None if settings is None else OpenAICompatibleLLM(settings)
