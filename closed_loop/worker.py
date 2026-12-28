"""The worker (part of T21): ``agent.requests`` to the agent and ``user.alerts`` to the action API.

One message at a time::

    decide -> send to the API -> wait for its answer -> commit that message's offset

The offset comes last, so after a crash the message comes again. The API keeps the first decision: the same
action is answered with 200, another one with 409, and both mean that the payment is decided.
"""

from __future__ import annotations

import json
import logging
import math
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from http.client import HTTPException
from typing import Any

from confluent_kafka import Consumer, KafkaException, TopicPartition

from agent.schemas import AgentRequest
from infra.settings import Settings
from ingestion.schemas import storable_text
from routing.router import AGENT_REQUESTS_TOPIC, USER_ALERTS_TOPIC

logger = logging.getLogger(__name__)

POLL_SECONDS = 1.0
KAFKA_TIMEOUT = 30.0
REQUEST_TIMEOUT = 10.0
RETRY_PAUSE = 0.5

# A system proxy must not see the calls to 127.0.0.1.
_HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class WorkerError(RuntimeError):
    """The worker cannot continue without losing a decision."""


class Worker:
    """Takes both queues to the action API. After any exception, discard it and start a new one."""

    def __init__(
        self,
        consumer: Any,
        agent: Any,
        api_url: str,
        *,
        topic_prefix: str,
        model_version: int,
        retry_seconds: float = 60.0,
        should_stop: Callable[[], bool] = lambda: False,
    ) -> None:
        self._consumer = consumer
        self._agent = agent
        self._api_url = api_url.rstrip("/")
        self._prefix = topic_prefix
        self._model_version = model_version
        self._retry_seconds = retry_seconds
        self._should_stop = should_stop

    def run(self) -> None:
        """Work until asked to stop."""
        while not self._should_stop():
            message = self._consumer.poll(POLL_SECONDS)
            if message is None:
                continue
            if message.error():  # stopping is safe, skipping could lose a payment
                raise KafkaException(message.error())
            self._handle(message)

    def _handle(self, message: Any) -> None:
        started = time.perf_counter()
        request, body = self._parse(message)
        if request is None:
            action, source, tools = "ALERT_USER", "router", []
        else:
            # The agent would read this model's bands as those of the router's model.
            if request.model_version != self._model_version:
                raise WorkerError(
                    f"{request.event_id} was scored by the router with model v{request.model_version}, but this "
                    f"worker has v{self._model_version}: put that model back (models/CURRENT), then restart the MCP server and the worker"
                )
            decision = self._agent.decide(request)
            action, source, tools = decision.action, decision.source, decision.tools_used
            body = {
                "event_id": decision.event_id,
                "decided_by": "agent" if source == "agent" else "fallback_policy",
                "reason": decision.reason,
                "route": request.risk_band,
                "risk_score": request.score,
                "model_version": str(request.model_version),
                "latency_ms": math.ceil((time.perf_counter() - started) * 1000),
            }
        # A NUL or a lone surrogate from the LLM would be refused by PostgreSQL after every restart again.
        body["reason"] = storable_text(body["reason"])
        body["topic_prefix"] = self._prefix
        if not self._send(action, body):
            return  # asked to stop while the API was away: no commit, so the message comes again
        self._commit(message)
        logger.info(
            "%s: %s by %s, tools %s, %.1f s",
            body["event_id"], action, source, ",".join(tools) or "none", time.perf_counter() - started,
        )

    def _parse(self, message: Any) -> tuple[AgentRequest | None, dict[str, Any]]:
        """An agent request, or None and the body that passes on a router's alert."""
        try:
            data = json.loads(message.value())
            if message.topic() != self._prefix + USER_ALERTS_TOPIC:
                return AgentRequest(**data), {}
            return None, {"event_id": data["event_id"], "decided_by": "router", "reason": data["reason"]}
        except (ValueError, TypeError, KeyError) as exc:
            raise WorkerError(
                f"cannot read the message at {message.topic()} partition {message.partition()} "
                f"offset {message.offset()}: {type(exc).__name__}: {exc}"
            ) from exc

    def _send(self, action: str, body: dict[str, Any]) -> bool:
        """True once the API holds a decision for the payment; False if asked to stop before that."""
        url = f"{self._api_url}/actions/{action}"
        request = urllib.request.Request(
            url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}, method="POST"
        )
        deadline = time.monotonic() + self._retry_seconds
        warned = False
        while True:
            try:
                try:
                    with _HTTP.open(request, timeout=REQUEST_TIMEOUT) as response:
                        status, text = response.status, response.read().decode("utf-8", errors="replace")
                except urllib.error.HTTPError as exc:  # an answer, so nothing to retry
                    status, text = exc.code, exc.read().decode("utf-8", errors="replace")
            except (OSError, HTTPException) as exc:  # refused, timed out or cut off; sending twice is safe
                if time.monotonic() >= deadline:
                    raise WorkerError(f"no answer from {url} for {self._retry_seconds:g} s: {exc}") from exc
                if not warned:
                    logger.warning("no answer from %s, trying again: %s", url, exc)
                    warned = True
                if self._should_stop():
                    return False
                time.sleep(RETRY_PAUSE)
                continue
            if status == 200:
                return True
            if status == 409:  # after a crash the agent may decide differently; the first decision stays
                logger.warning("%s: %s not taken: %s", body["event_id"], action, text)
                return True
            raise WorkerError(f"{url} answered {status} for {body['event_id']}: {text}")

    def _commit(self, message: Any) -> None:
        offset = TopicPartition(message.topic(), message.partition(), message.offset() + 1)
        for tp in self._consumer.commit(offsets=[offset], asynchronous=False):
            if tp.error:
                raise KafkaException(tp.error)


def assigned_consumer(settings: Settings, topic_prefix: str) -> Consumer:
    """A consumer of both queues, at the committed offsets of the group ``<prefix>worker``.

    ``assign()``, not ``subscribe()``: Kafka removes a subscribed consumer that spends 5 minutes on one
    message, and its commit then fails.
    """
    consumer = Consumer(
        {
            "bootstrap.servers": settings.kafka_bootstrap_servers,
            # IPv4: Docker Desktop on Windows answers about 40 ms later when "localhost" is reached over IPv6.
            "broker.address.family": "v4",
            "group.id": topic_prefix + "worker",
            "enable.auto.commit": False,
            "auto.offset.reset": "earliest",
        }
    )
    partitions = []
    for queue in (USER_ALERTS_TOPIC, AGENT_REQUESTS_TOPIC):
        topic = topic_prefix + queue
        found = consumer.list_topics(topic, timeout=KAFKA_TIMEOUT).topics[topic].partitions
        partitions += [TopicPartition(topic, p) for p in found]
    consumer.assign(partitions)
    return consumer
