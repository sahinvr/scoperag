-- ScopeRAG Neon Free PostgreSQL 16 setup script (run in Neon SQL Editor).
-- IMPORTANT: Replace CHANGE_ME_STRONG_PASSWORD with a unique random alphanumeric password
-- before executing. Omit explicit NOSUPERUSER/NOBYPASSRLS flags during CREATE ROLE because
-- managed Neon's neondb_owner is not a global superuser; PostgreSQL defaults both rolsuper
-- and rolbypassrls to FALSE. NEVER create scoperag_app via the Neon Console Roles UI, which
-- attaches neon_superuser (BYPASSRLS).

CREATE EXTENSION IF NOT EXISTS vector;

DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'scoperag_app') THEN
        CREATE ROLE scoperag_app LOGIN PASSWORD 'CHANGE_ME_STRONG_PASSWORD';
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

-- Confirm BOTH rolsuper and rolbypassrls are FALSE before running migrations and starting the API:
SELECT rolname, rolsuper, rolbypassrls
FROM pg_roles
WHERE rolname = 'scoperag_app';
