-- Runs once, when the PostgreSQL volume is first created (docker compose up on an empty volume).
-- To run the init scripts again: docker compose down -v && docker compose up -d
--
-- Table definitions belong to T06 (schema design): add them here as 001_*.sql, 002_*.sql, ...
-- The files run in name order.

-- All times in the project are UTC (see docs/SIMULATOR_INTERFACE.md, section 3.6).
DO $$
BEGIN
    EXECUTE format('ALTER DATABASE %I SET timezone TO %L', current_database(), 'UTC');
END
$$;
