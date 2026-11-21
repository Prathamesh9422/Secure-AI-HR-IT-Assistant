-- Run with psql as a PostgreSQL administrator connected to the postgres database.
-- This script is only for the fictional secure_hr_it demo.
\set ON_ERROR_STOP on

DO $setup$
BEGIN
    IF current_database() <> 'postgres' THEN
        RAISE EXCEPTION 'Start this setup from the postgres maintenance database.';
    END IF;
END;
$setup$;

-- CREATE DATABASE cannot run inside a transaction.
SELECT 'CREATE DATABASE secure_hr_it'
WHERE NOT EXISTS (
    SELECT 1 FROM pg_catalog.pg_database WHERE datname = 'secure_hr_it'
)
\gexec

\connect secure_hr_it
BEGIN;
SET LOCAL search_path = pg_catalog;

DO $setup$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_roles WHERE rolname = 'secure_hr_it_app'
    ) THEN
        CREATE ROLE secure_hr_it_app LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE
            NOINHERIT NOREPLICATION NOBYPASSRLS;
    ELSIF EXISTS (
        SELECT 1 FROM pg_roles
        WHERE rolname = 'secure_hr_it_app'
          AND (NOT rolcanlogin OR rolsuper OR rolcreatedb OR rolcreaterole
               OR rolreplication OR rolbypassrls)
    ) OR EXISTS (
        SELECT 1 FROM pg_auth_members AS membership
        JOIN pg_roles AS member ON member.oid = membership.member
        WHERE member.rolname = 'secure_hr_it_app'
    ) THEN
        RAISE EXCEPTION 'The existing secure_hr_it_app role is not a restricted standalone login.';
    END IF;
END;
$setup$;

CREATE TABLE IF NOT EXISTS public.employees (
    employee_id text PRIMARY KEY,
    employee_name text NOT NULL,
    department text NOT NULL,
    leave_balance integer NOT NULL CHECK (leave_balance >= 0)
);

-- Keep existing rows intact. A conflicting demo balance rolls back this transaction.
INSERT INTO public.employees (employee_id, employee_name, department, leave_balance)
VALUES
    ('E101', 'Mira Vale', 'People Operations', 12),
    ('E102', 'Rowan Finch', 'IT Support', 8),
    ('E103', 'Tessa Brook', 'Facilities', 15)
ON CONFLICT (employee_id) DO NOTHING;

DO $setup$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM public.employees WHERE employee_id = 'E101' AND leave_balance = 12
    ) OR NOT EXISTS (
        SELECT 1 FROM public.employees WHERE employee_id = 'E102' AND leave_balance = 8
    ) THEN
        RAISE EXCEPTION 'Existing demo balances differ from the expected values. No table changes were committed.';
    END IF;

    IF has_any_column_privilege('secure_hr_it_app', 'public.employees', 'INSERT, UPDATE, REFERENCES')
       OR has_table_privilege('secure_hr_it_app', 'public.employees', 'DELETE, TRUNCATE, TRIGGER')
       OR has_column_privilege('secure_hr_it_app', 'public.employees', 'employee_name', 'SELECT')
       OR has_column_privilege('secure_hr_it_app', 'public.employees', 'department', 'SELECT')
       OR has_schema_privilege('secure_hr_it_app', 'public', 'CREATE')
       OR has_database_privilege('secure_hr_it_app', current_database(), 'CREATE') THEN
        RAISE EXCEPTION 'The existing application role already has broader access than the demo requires.';
    END IF;
END;
$setup$;

GRANT CONNECT ON DATABASE secure_hr_it TO secure_hr_it_app;
GRANT USAGE ON SCHEMA public TO secure_hr_it_app;
GRANT SELECT (employee_id, leave_balance) ON public.employees TO secure_hr_it_app;
COMMIT;
