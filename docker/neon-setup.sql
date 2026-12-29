-- ScopeRAG Neon Free PostgreSQL 16/17 setup script (run in Neon SQL Editor).
-- IMPORTANT: Replace CHANGE_ME_STRONG_PASSWORD with a unique random password before executing.
-- This creates a strictly restricted runtime role with NOBYPASSRLS so FORCE ROW LEVEL SECURITY
-- cannot be bypassed by application code.

CREATE EXTENSION IF NOT EXISTS vector;

DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'scoperag_app') THEN
        CREATE ROLE scoperag_app
            LOGIN
            PASSWORD 'CHANGE_ME_STRONG_PASSWORD'
            NOSUPERUSER
            NOCREATEDB
            NOCREATEROLE
            NOBYPASSRLS;
    ELSE
        ALTER ROLE scoperag_app
            NOSUPERUSER
            NOCREATEDB
            NOCREATEROLE
            NOBYPASSRLS;
    END IF;
END
$$;

GRANT USAGE ON SCHEMA public TO scoperag_app;
GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA public TO scoperag_app;
GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO scoperag_app;

ALTER DEFAULT PRIVILEGES IN SCHEMA public
    GRANT SELECT, INSERT, UPDATE, DELETE ON TABLES TO scoperag_app;
ALTER DEFAULT PRIVILEGES IN SCHEMA public
    GRANT USAGE, SELECT ON SEQUENCES TO scoperag_app;

-- Confirm rolbypassrls is FALSE before running migrations and starting the API:
SELECT rolname, rolsuper, rolbypassrls
FROM pg_roles
WHERE rolname = 'scoperag_app';
