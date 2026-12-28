-- ScopeRAG database bootstrap script.
-- Safe to run multiple times (idempotent).
-- Note: On managed PostgreSQL providers like Neon, run this via SQL so
-- scoperag_app does NOT inherit provider superuser/BYPASSRLS roles.

CREATE EXTENSION IF NOT EXISTS vector;

DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'scoperag_app') THEN
        CREATE ROLE scoperag_app
            LOGIN
            PASSWORD 'scoperag_app_dev'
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
