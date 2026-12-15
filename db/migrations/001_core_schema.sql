-- 001_core_schema.sql (T06): core tables of the fraud pipeline.
--
-- Applied by infra/migrate.py (python -m infra.migrate), in one transaction. Never edit this file after it
-- has been applied anywhere (the runner checks its checksum): add 002_*.sql instead.
--
-- run_id separates simulation runs (dev runs, each benchmark system run); every table carries it.
-- All times are timestamptz (UTC, see db/init/000_database_settings.sql).

CREATE TABLE transactions (
    run_id text NOT NULL,
    event_id text NOT NULL,
    event_time timestamptz NOT NULL,
    ingest_time timestamptz NOT NULL,
    user_id text NOT NULL,
    card_id text NOT NULL,
    card_type text NOT NULL CHECK (card_type IN ('debit', 'credit')),
    amount numeric(12, 2) NOT NULL CHECK (amount > 0 AND amount <> 'NaN'),
    currency char(3) NOT NULL,
    channel char(1) NOT NULL CHECK (channel IN ('W', 'H', 'C', 'S', 'R')),
    merchant_category text NOT NULL,
    merchant_id text NOT NULL,
    billing_country char(2) NOT NULL,
    shipping_country char(2),
    ip_country char(2),
    device_hash text,
    email_domain text,
    payload_hash text NOT NULL,
    PRIMARY KEY (run_id, event_id)
);
CREATE INDEX transactions_card_time_idx ON transactions (run_id, card_id, event_time);
CREATE INDEX transactions_user_time_idx ON transactions (run_id, user_id, event_time);
CREATE INDEX transactions_ingest_time_idx ON transactions (run_id, ingest_time);
COMMENT ON TABLE transactions IS
    'Processed transactions: validated, deduplicated and normalized transactions.raw events. Written by the ingestion service (T07).';

CREATE TABLE context_events (
    run_id text NOT NULL,
    event_id text NOT NULL,
    event_time timestamptz NOT NULL,
    ingest_time timestamptz NOT NULL,
    user_id text NOT NULL,
    card_id text NOT NULL,
    event_type text NOT NULL CHECK (event_type IN ('new_device', 'login_anomaly', 'vpn_proxy', 'session')),
    vpn_proxy boolean NOT NULL,
    vpn_proxy_source text CHECK (vpn_proxy_source IN ('ieee', 'synthetic')),
    new_device boolean NOT NULL,
    device_first_seen timestamptz,
    login_anomaly boolean NOT NULL,
    payload_hash text NOT NULL,
    PRIMARY KEY (run_id, event_id),
    CONSTRAINT context_events_vpn_consistency_check CHECK (vpn_proxy OR vpn_proxy_source IS NULL),
    CONSTRAINT context_events_device_consistency_check CHECK (new_device OR device_first_seen IS NULL)
);
CREATE INDEX context_events_card_time_idx ON context_events (run_id, card_id, event_time);
CREATE INDEX context_events_user_time_idx ON context_events (run_id, user_id, event_time);
CREATE INDEX context_events_ingest_time_idx ON context_events (run_id, ingest_time);
COMMENT ON TABLE context_events IS
    'Processed user.context.events (new device, login anomaly, VPN/proxy, session signals): validated, deduplicated and normalized. Written by the ingestion service (T07).';

CREATE TABLE decisions (
    decision_id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    run_id text NOT NULL,
    event_id text NOT NULL,
    decided_at timestamptz NOT NULL,
    action text NOT NULL CHECK (action IN ('ALLOW', 'ALERT_USER', 'CANCEL')),
    decided_by text NOT NULL CHECK (decided_by IN
        ('router', 'agent', 'fallback_policy', 'rules_baseline', 'ml_baseline', 'alert_timeout', 'user_reply')),
    route text CHECK (route IN ('low', 'medium', 'high')),
    risk_score numeric(5, 2) CHECK (risk_score >= 0 AND risk_score <= 100),
    model_version text,
    reason text,
    latency_ms integer CHECK (latency_ms >= 0),
    FOREIGN KEY (run_id, event_id) REFERENCES transactions (run_id, event_id)
);
CREATE INDEX decisions_event_idx ON decisions (run_id, event_id, decided_at);
CREATE INDEX decisions_decided_at_idx ON decisions (run_id, decided_at);
COMMENT ON TABLE decisions IS
    'Decisions on transactions (ALLOW / ALERT_USER / CANCEL), one row per decision step. Written by the router, agent and fallback policy (T16/T18/T24).';

CREATE TABLE labels (
    label_id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    run_id text NOT NULL,
    event_id text NOT NULL,
    source text NOT NULL CHECK (source IN ('user_confirmed', 'user_reported_fraud', 'alert_timeout', 'confirmed_fraud')),
    label text NOT NULL CHECK (label IN ('legit', 'fraud', 'uncertain')),
    label_time timestamptz NOT NULL,  -- when the system learned it (simulated time); point-in-time joins use it
    recorded_at timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT labels_source_label_check CHECK (
        (source = 'user_confirmed' AND label = 'legit')
        OR (source IN ('user_reported_fraud', 'confirmed_fraud') AND label = 'fraud')
        OR (source = 'alert_timeout' AND label = 'uncertain')
    ),
    UNIQUE (run_id, event_id, source),
    FOREIGN KEY (run_id, event_id) REFERENCES transactions (run_id, event_id)
);
CREATE INDEX labels_label_time_idx ON labels (run_id, label_time);
COMMENT ON TABLE labels IS
    'Delayed labels; label_time is when the system learned the label (simulated time), for point-in-time joins. Written by the simulator feedback loop (T20).';

CREATE TABLE support_tickets (
    ticket_id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    run_id text NOT NULL,
    event_id text NOT NULL,
    user_id text NOT NULL,
    card_id text NOT NULL,
    reason text NOT NULL CHECK (reason IN ('legit_payment_cancelled', 'alert_timeout', 'other')),
    opened_at timestamptz NOT NULL,
    resolved_at timestamptz,
    penalty_cost numeric(10, 2) NOT NULL DEFAULT 0 CHECK (penalty_cost >= 0 AND penalty_cost <> 'NaN'),
    note text,
    -- strictly after: a ticket is open for a positive time, so support_queue_log never drops below 0
    CONSTRAINT support_tickets_resolved_at_check CHECK (resolved_at > opened_at),
    FOREIGN KEY (run_id, event_id) REFERENCES transactions (run_id, event_id)
);
CREATE INDEX support_tickets_opened_at_idx ON support_tickets (run_id, opened_at);
CREATE INDEX support_tickets_open_idx ON support_tickets (run_id) WHERE resolved_at IS NULL;
COMMENT ON TABLE support_tickets IS
    'Support queue: tickets opened when a legitimate payment was wrongly cancelled, with a penalty cost. Written by the simulator feedback loop (T20).';

-- One row per ticket open (+1) or resolve (-1), with the running queue length per run.
-- At equal timestamps resolves count before opens, then ticket_id breaks ties.
CREATE VIEW support_queue_log AS
SELECT run_id, ticket_id, at, change,
       SUM(change) OVER (PARTITION BY run_id ORDER BY at, change, ticket_id
                         ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS queue_length
FROM (SELECT run_id, ticket_id, opened_at AS at, 1 AS change FROM support_tickets
      UNION ALL
      SELECT run_id, ticket_id, resolved_at, -1 FROM support_tickets WHERE resolved_at IS NOT NULL) e;
COMMENT ON VIEW support_queue_log IS
    'Support queue log: one row per ticket open (+1) or resolve (-1) with the running queue length per run_id. Derived from support_tickets.';

CREATE TABLE dead_letter_events (
    dlq_id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    run_id text NOT NULL,
    stream text NOT NULL,
    received_at timestamptz NOT NULL,
    error_type text NOT NULL
        CHECK (error_type IN ('invalid_json', 'unknown_stream', 'schema_validation', 'event_id_conflict')),
    errors jsonb NOT NULL,
    event_id text,
    raw_payload text NOT NULL,
    source text NOT NULL
);
CREATE INDEX dead_letter_events_stream_time_idx ON dead_letter_events (run_id, stream, received_at);
COMMENT ON TABLE dead_letter_events IS
    'Dead-letter queue: raw messages the ingestion service rejected (invalid JSON, unknown stream, schema validation, event_id conflict), with the errors. Written by the ingestion service (T07).';
