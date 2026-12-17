"""Verify the merged validated topic preserves source order and stream identity."""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import pytest

from ingestion.contracts import STREAM_CONTEXT, STREAM_LABELS, STREAM_TRANSACTIONS, VALIDATED_TOPIC, ValidEvent
from ingestion.__main__ import run_loop
from ingestion.sinks.kafka import ValidatedTopicSink
from ingestion.sources import KafkaSource, SequenceOrderError, _message_ingest_seq


class FakeProducer:
    def __init__(self) -> None:
        self.messages: list[tuple[str, dict]] = []

    def produce(self, topic: str, **kwargs) -> None:
        self.messages.append((topic, kwargs))

    def poll(self, timeout: float) -> None:
        pass

    def flush(self, timeout: float) -> int:
        return 0


def event(stream: str, seq: int, card_id: str = "card-1") -> ValidEvent:
    return ValidEvent(
        stream=stream,
        record_id=f"event-{seq}",
        card_id=card_id,
        data={"event_id": f"event-{seq}", "ingest_seq": seq, "card_id": card_id},
    )


def test_validated_sink_merges_streams_by_sequence_and_card_key() -> None:
    producer = FakeProducer()
    sink = ValidatedTopicSink("unused", producer=producer)

    sink.write([
        event(STREAM_TRANSACTIONS, 3),
        event(STREAM_CONTEXT, 1),
        event(STREAM_TRANSACTIONS, 2),
    ])

    assert [topic for topic, _ in producer.messages] == [VALIDATED_TOPIC] * 3
    assert [json.loads(kwargs["value"])["ingest_seq"] for _, kwargs in producer.messages] == [1, 2, 3]
    assert [json.loads(kwargs["value"])["stream"] for _, kwargs in producer.messages] == [
        STREAM_CONTEXT, STREAM_TRANSACTIONS, STREAM_TRANSACTIONS,
    ]
    assert {kwargs["key"] for _, kwargs in producer.messages} == {"card-1"}


def test_validated_sink_rejects_order_regression_across_writes() -> None:
    producer = FakeProducer()
    sink = ValidatedTopicSink("unused", producer=producer)
    sink.write([event(STREAM_TRANSACTIONS, 2)])

    with pytest.raises(RuntimeError, match="order regressed"):
        sink.write([event(STREAM_CONTEXT, 1)])

    assert len(producer.messages) == 1


def test_validated_sink_does_not_publish_labels() -> None:
    producer = FakeProducer()
    sink = ValidatedTopicSink("unused", producer=producer)
    sink.write([event(STREAM_TRANSACTIONS, 1), event(STREAM_LABELS, 2)])

    assert len(producer.messages) == 1
    assert json.loads(producer.messages[0][1]["value"])["stream"] == STREAM_TRANSACTIONS


def test_kafka_poll_order_key_uses_shared_sequence() -> None:
    assert sorted(
        [b'{"ingest_seq":3}', b'{"ingest_seq":1}', b'{"ingest_seq":2}'],
        key=_message_ingest_seq,
    ) == [b'{"ingest_seq":1}', b'{"ingest_seq":2}', b'{"ingest_seq":3}']


def test_kafka_source_sorts_both_raw_topics_by_shared_sequence(monkeypatch) -> None:
    class FakeMessage:
        def __init__(self, topic: str, seq: int) -> None:
            self._topic = topic
            self._seq = seq

        def error(self):
            return None

        def topic(self):
            return self._topic

        def value(self):
            return json.dumps({"ingest_seq": self._seq}).encode()

        def partition(self):
            return 0

        def offset(self):
            return self._seq

    class FakeConsumer:
        def __init__(self) -> None:
            self.batches = [[
                FakeMessage("user.context.events", 2),
                FakeMessage("transactions.raw", 1),
            ]]
            self.commit_count = 0

        def subscribe(self, topics) -> None:
            self.topics = topics

        def consume(self, max_messages, timeout_s):
            return self.batches.pop(0) if self.batches else []

        def commit(self, asynchronous=False) -> None:
            self.commit_count += 1

        def close(self) -> None:
            pass

    class Checkpoint:
        last_seq = 0

        def load(self) -> int:
            return self.last_seq

        def save(self, last_seq: int) -> None:
            self.last_seq = last_seq

    monkeypatch.setitem(
        sys.modules,
        "confluent_kafka",
        SimpleNamespace(
            KafkaError=SimpleNamespace(_PARTITION_EOF=-1, _NO_OFFSET=-2),
            KafkaException=Exception,
        ),
    )
    consumer = FakeConsumer()
    checkpoint = Checkpoint()
    source = KafkaSource("unused", consumer=consumer, checkpoint_store=checkpoint)

    messages = source.poll(10, 0)

    assert [json.loads(message.payload)["ingest_seq"] for message in messages] == [1, 2]
    source.commit()
    assert checkpoint.last_seq == 2
    assert consumer.commit_count == 1


def test_kafka_source_waits_for_missing_sequence_across_polls(monkeypatch) -> None:
    class FakeMessage:
        def __init__(self, seq: int) -> None:
            self.seq = seq

        def error(self):
            return None

        def topic(self):
            return "transactions.raw"

        def value(self):
            return json.dumps({"ingest_seq": self.seq}).encode()

        def partition(self):
            return 0

        def offset(self):
            return self.seq

    class FakeConsumer:
        batches = [[FakeMessage(2)], [FakeMessage(1)]]
        commit_count = 0

        def subscribe(self, topics) -> None:
            pass

        def consume(self, max_messages, timeout_s):
            return self.batches.pop(0) if self.batches else []

        def commit(self, asynchronous=False) -> None:
            self.commit_count += 1

        def close(self) -> None:
            pass

    class Checkpoint:
        last_seq = 0

        def load(self) -> int:
            return self.last_seq

        def save(self, last_seq: int) -> None:
            self.last_seq = last_seq

    monkeypatch.setitem(
        sys.modules,
        "confluent_kafka",
        SimpleNamespace(
            KafkaError=SimpleNamespace(_PARTITION_EOF=-1, _NO_OFFSET=-2),
            KafkaException=Exception,
        ),
    )
    consumer = FakeConsumer()
    source = KafkaSource("unused", consumer=consumer, checkpoint_store=Checkpoint())

    assert source.poll(10, 0) == []
    assert source.has_pending
    source.commit()
    assert consumer.commit_count == 0
    messages = source.poll(10, 0)
    assert [json.loads(message.payload)["ingest_seq"] for message in messages] == [1, 2]
    assert not source.has_pending


def test_kafka_source_rejects_a_persistent_sequence_gap(monkeypatch) -> None:
    class FakeMessage:
        def error(self):
            return None

        def topic(self):
            return "transactions.raw"

        def value(self):
            return b'{"ingest_seq":2}'

        def partition(self):
            return 0

        def offset(self):
            return 2

    class FakeConsumer:
        def subscribe(self, topics) -> None:
            pass

        def consume(self, max_messages, timeout_s):
            return [FakeMessage()]

        def close(self) -> None:
            pass

    class Checkpoint:
        def load(self) -> int:
            return 0

        def save(self, last_seq: int) -> None:
            pass

    monkeypatch.setitem(sys.modules, "confluent_kafka", SimpleNamespace(
        KafkaError=SimpleNamespace(_PARTITION_EOF=-1)
    ))
    now = [0.0]
    source = KafkaSource(
        "unused",
        consumer=FakeConsumer(),
        checkpoint_store=Checkpoint(),
        sequence_gap_timeout=2,
        clock=lambda: now[0],
    )

    assert source.poll(10, 0) == []
    now[0] = 2.0
    with pytest.raises(SequenceOrderError, match="timed out waiting for ingest_seq 1"):
        source.poll(10, 0)


def test_kafka_source_stops_when_reorder_buffer_is_full(monkeypatch) -> None:
    class FakeMessage:
        def __init__(self, seq: int) -> None:
            self.seq = seq

        def error(self):
            return None

        def topic(self):
            return "transactions.raw"

        def value(self):
            return json.dumps({"ingest_seq": self.seq}).encode()

        def partition(self):
            return 0

        def offset(self):
            return self.seq

    class FakeConsumer:
        def subscribe(self, topics) -> None:
            pass

        def consume(self, max_messages, timeout_s):
            return [FakeMessage(2), FakeMessage(3)]

        def close(self) -> None:
            pass

    class Checkpoint:
        def load(self) -> int:
            return 0

        def save(self, last_seq: int) -> None:
            pass

    monkeypatch.setitem(
        sys.modules,
        "confluent_kafka",
        SimpleNamespace(KafkaError=SimpleNamespace(_PARTITION_EOF=-1)),
    )
    source = KafkaSource(
        "unused", consumer=FakeConsumer(), checkpoint_store=Checkpoint(), max_reorder_buffer=1
    )

    with pytest.raises(SequenceOrderError, match="exceeded the 1-record reorder buffer"):
        source.poll(10, 0)


def test_kafka_source_dlqs_but_does_not_commit_unsequenced_record(monkeypatch) -> None:
    class FakeMessage:
        def error(self):
            return None

        def topic(self):
            return "transactions.raw"

        def value(self):
            return b'{"event_id":"missing-sequence"}'

        def partition(self):
            return 0

        def offset(self):
            return 4

    class FakeConsumer:
        commit_count = 0

        def subscribe(self, topics) -> None:
            pass

        def consume(self, max_messages, timeout_s):
            return [FakeMessage()]

        def commit(self, asynchronous=False) -> None:
            self.commit_count += 1

        def close(self) -> None:
            pass

    class Checkpoint:
        def load(self) -> int:
            return 0

        def save(self, last_seq: int) -> None:
            pass

    monkeypatch.setitem(
        sys.modules,
        "confluent_kafka",
        SimpleNamespace(
            KafkaError=SimpleNamespace(_PARTITION_EOF=-1, _NO_OFFSET=-2),
            KafkaException=Exception,
        ),
    )
    consumer = FakeConsumer()
    source = KafkaSource("unused", consumer=consumer, checkpoint_store=Checkpoint())

    messages = source.poll(10, 0)
    assert len(messages) == 1
    source.commit()
    assert consumer.commit_count == 0
    with pytest.raises(SequenceOrderError, match="no usable ingest_seq"):
        source.poll(10, 0)
    with pytest.raises(SequenceOrderError, match="unsequenced record"):
        source.close()


def test_run_loop_does_not_idle_stop_while_waiting_for_sequence_gap() -> None:
    class Source:
        polls = 0

        @property
        def has_pending(self) -> bool:
            return self.polls == 1

        def poll(self, max_messages: int, timeout_s: float):
            self.polls += 1
            return []

        def commit(self) -> None:
            pass

    class Pipeline:
        def checkpoint(self) -> None:
            pass

        @property
        def totals(self):
            return SimpleNamespace(received=0, accepted=0, duplicates=0, rejected_total=0, rejected={})

    source = Source()
    run_loop(
        source,
        Pipeline(),
        should_stop=lambda: source.polls >= 2,
        stop_when_idle=0,
        clock=lambda: 0,
    )

    assert source.polls == 2


def test_kafka_source_skips_replayed_prefix_after_checkpoint(monkeypatch) -> None:
    class FakeMessage:
        def __init__(self, seq: int) -> None:
            self.seq = seq

        def error(self):
            return None

        def topic(self):
            return "transactions.raw"

        def value(self):
            return json.dumps({"ingest_seq": self.seq}).encode()

        def partition(self):
            return 0

        def offset(self):
            return self.seq

    class FakeConsumer:
        def subscribe(self, topics) -> None:
            pass

        def consume(self, max_messages, timeout_s):
            return [FakeMessage(1), FakeMessage(2), FakeMessage(3)]

        def commit(self, asynchronous=False) -> None:
            pass

        def close(self) -> None:
            pass

    class Checkpoint:
        saved = None

        def load(self) -> int:
            return 2

        def save(self, last_seq: int) -> None:
            self.saved = last_seq

    monkeypatch.setitem(
        sys.modules,
        "confluent_kafka",
        SimpleNamespace(
            KafkaError=SimpleNamespace(_PARTITION_EOF=-1, _NO_OFFSET=-2),
            KafkaException=Exception,
        ),
    )
    checkpoint = Checkpoint()
    source = KafkaSource("unused", consumer=FakeConsumer(), checkpoint_store=checkpoint)

    messages = source.poll(10, 0)

    assert [json.loads(message.payload)["ingest_seq"] for message in messages] == [3]
    source.commit()
    assert checkpoint.saved == 3
