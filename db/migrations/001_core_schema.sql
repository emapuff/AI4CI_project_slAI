-- T06: core schema. Applied by infra/migrate.py (python -m infra.migrate).
--
-- transactions_raw, user_context_events and labels are exactly the tables of docs/WEEK2_CONTRACTS.md
-- section 6 (tests/test_db_schema.py compares them with that document). The other tables are ours:
-- decisions, support tickets and the dead-letter queue.
--
-- One database holds one simulation run: event_id and ingest_seq are unique per run, so each benchmark
-- run gets its own database (docs/INGESTION.md). All times are UTC.

CREATE TABLE transactions_raw (
    event_id          TEXT PRIMARY KEY,
    event_time        TIMESTAMPTZ NOT NULL,
    ingest_time       TIMESTAMPTZ NOT NULL,
    ingest_seq        BIGINT NOT NULL UNIQUE,
    user_id           TEXT NOT NULL,
    card_id           TEXT NOT NULL,
    card_type         TEXT NOT NULL CHECK (card_type IN ('debit', 'credit')),
    amount            NUMERIC(12, 2) NOT NULL CHECK (amount > 0),
    currency          CHAR(3) NOT NULL,
    channel           TEXT NOT NULL CHECK (channel IN ('W', 'H', 'C', 'S', 'R')),
    merchant_category TEXT NOT NULL,
    merchant_id       TEXT NOT NULL,
    billing_country   CHAR(2),
    shipping_country  CHAR(2),
    ip_country        CHAR(2),
    device_hash       TEXT,
    email_domain      TEXT,
    CHECK (event_time <= ingest_time)
);
CREATE INDEX ON transactions_raw (card_id, ingest_seq);
COMMENT ON TABLE transactions_raw IS
    'Validated, deduplicated, normalized transactions. Written by the ingestion service (T07).';

CREATE TABLE user_context_events (
    event_id          TEXT PRIMARY KEY,
    event_time        TIMESTAMPTZ NOT NULL,
    ingest_time       TIMESTAMPTZ NOT NULL,
    ingest_seq        BIGINT NOT NULL UNIQUE,
    user_id           TEXT NOT NULL,
    card_id           TEXT NOT NULL,
    event_type        TEXT NOT NULL CHECK (event_type IN ('session', 'vpn_proxy', 'new_device', 'login_anomaly')),
    vpn_proxy         BOOLEAN NOT NULL,
    vpn_proxy_source  TEXT CHECK (vpn_proxy_source IN ('synthetic', 'ieee')),
    new_device        BOOLEAN NOT NULL,
    device_first_seen TIMESTAMPTZ,
    login_anomaly     BOOLEAN NOT NULL,
    CHECK (event_time <= ingest_time)
);
CREATE INDEX ON user_context_events (card_id, ingest_seq);
COMMENT ON TABLE user_context_events IS
    'Validated, deduplicated, normalized user context events. Written by the ingestion service (T07).';

CREATE TABLE labels (
    label_id     TEXT PRIMARY KEY,
    event_id     TEXT NOT NULL REFERENCES transactions_raw (event_id),
    card_id      TEXT NOT NULL,
    label        TEXT NOT NULL CHECK (label IN ('fraud', 'legit', 'uncertain')),
    label_source TEXT NOT NULL CHECK (label_source IN ('fraud_report', 'alert_reply', 'alert_timeout')),
    label_time   TIMESTAMPTZ NOT NULL
);
CREATE INDEX ON labels (event_id);
COMMENT ON TABLE labels IS
    'Delayed labels; label_time is when the answer became known. Written by the ingestion service from labels*.jsonl.';

CREATE TABLE decisions (
    decision_id   BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    event_id      TEXT NOT NULL REFERENCES transactions_raw (event_id),
    decided_at    TIMESTAMPTZ NOT NULL,
    action        TEXT NOT NULL CHECK (action IN ('ALLOW', 'ALERT_USER', 'CANCEL')),
    decided_by    TEXT NOT NULL CHECK (decided_by IN
        ('router', 'agent', 'fallback_policy', 'rules_baseline', 'ml_baseline', 'alert_timeout', 'user_reply')),
    route         TEXT CHECK (route IN ('low', 'medium', 'high')),
    risk_score    NUMERIC(5, 2) CHECK (risk_score >= 0 AND risk_score <= 100),
    model_version TEXT,
    reason        TEXT,
    latency_ms    INTEGER CHECK (latency_ms >= 0)
);
CREATE INDEX ON decisions (event_id, decided_at);
CREATE INDEX ON decisions (decided_at);
COMMENT ON TABLE decisions IS
    'Every decision on a transaction. Written by the router, agent and fallback policy (T16, T18, T24).';

CREATE TABLE support_tickets (
    ticket_id    BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    event_id     TEXT NOT NULL REFERENCES transactions_raw (event_id),
    user_id      TEXT NOT NULL,
    card_id      TEXT NOT NULL,
    reason       TEXT NOT NULL CHECK (reason IN ('legit_payment_cancelled', 'alert_timeout', 'other')),
    opened_at    TIMESTAMPTZ NOT NULL,
    -- strictly after opened_at, so the running queue length below is never negative
    resolved_at  TIMESTAMPTZ CONSTRAINT support_tickets_resolved_after_opened CHECK (resolved_at > opened_at),
    -- NaN sorts above every number in PostgreSQL, so ">= 0" alone would accept it
    penalty_cost NUMERIC(10, 2) NOT NULL DEFAULT 0 CHECK (penalty_cost >= 0 AND penalty_cost <> 'NaN'),
    note         TEXT
);
CREATE INDEX ON support_tickets (opened_at);
COMMENT ON TABLE support_tickets IS
    'Support queue: legitimate payments that were wrongly cancelled, with a penalty cost. Written by the simulator feedback (T20).';

-- One row per ticket open (+1) or resolve (-1), with the running queue length.
-- At equal timestamps resolves count before opens, then ticket_id breaks ties.
CREATE VIEW support_queue_log AS
SELECT ticket_id, at, change,
       SUM(change) OVER (ORDER BY at, change, ticket_id
                         ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS queue_length
FROM (SELECT ticket_id, opened_at AS at, 1 AS change FROM support_tickets
      UNION ALL
      SELECT ticket_id, resolved_at, -1 FROM support_tickets WHERE resolved_at IS NOT NULL) e;

-- Columns and reason codes of docs/WEEK2_CONTRACTS.md section 6, "DLQ and duplicates".
CREATE TABLE dead_letter_events (
    dlq_id      BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    received_at TIMESTAMPTZ NOT NULL,
    stream      TEXT NOT NULL,
    reason_code TEXT NOT NULL CHECK (reason_code IN
        ('missing_field', 'bad_type', 'bad_value', 'event_after_ingest', 'duplicate_conflict')),
    error       TEXT NOT NULL,
    raw_record  TEXT NOT NULL
);
CREATE INDEX ON dead_letter_events (stream, received_at);
COMMENT ON TABLE dead_letter_events IS
    'Dead-letter queue: records the ingestion service rejected, and why. received_at is wall-clock time.';
