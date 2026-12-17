-- Durable high-water mark for the cross-topic ingest_seq merger.
-- One topic prefix represents one simulation run because simulator sequences restart at 1.
CREATE TABLE ingestion_order_checkpoints (
    topic_prefix   TEXT PRIMARY KEY,
    consumer_group TEXT NOT NULL,
    last_ingest_seq BIGINT NOT NULL DEFAULT 0 CHECK (last_ingest_seq >= 0),
    updated_at     TIMESTAMPTZ NOT NULL DEFAULT now()
);
COMMENT ON TABLE ingestion_order_checkpoints IS
    'Highest contiguous ingest_seq flushed by the Kafka merger for each run-scoped topic prefix.';
