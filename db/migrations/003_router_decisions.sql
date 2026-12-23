-- T16: what the traffic router needs from the decisions table.

-- NUMERIC(5, 2) stored a score of 0.3989 as 0.40, but the risk bands start at values like 0.4029:
-- the stored score must show why a payment got its route.
ALTER TABLE decisions ALTER COLUMN risk_score TYPE DOUBLE PRECISION;

-- Which run a router decision belongs to. Runs with the same seed have the same event_ids, so without this
-- a router pointed at another run's database would find its decisions already there and store nothing.
ALTER TABLE decisions ADD COLUMN topic_prefix TEXT;
COMMENT ON COLUMN decisions.topic_prefix IS 'Topic prefix (= simulation run) the router read the payment from; only set by the router.';

-- After a crash the router handles its last batch again. The first decision stays; the agent,
-- the user's reply or a timeout can still add their own decision for the same payment.
CREATE UNIQUE INDEX decisions_one_router_decision ON decisions (event_id) WHERE decided_by = 'router';
