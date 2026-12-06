"""Load the existing Olist warehouse into a dedicated local PostgreSQL database."""
from getpass import getpass
from pathlib import Path
import secrets
import sys

import pandas as pd
import psycopg
from dotenv import set_key
from psycopg import sql

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.warehouse import ROOT, load_sources, order_fact, warehouse_tables
from src.postgres_engine import connection_settings, ROLES


def pg_type(dtype):
    if pd.api.types.is_datetime64_any_dtype(dtype):
        return 'timestamp'
    if pd.api.types.is_bool_dtype(dtype):
        return 'boolean'
    if pd.api.types.is_integer_dtype(dtype):
        return 'bigint'
    if pd.api.types.is_float_dtype(dtype):
        return 'double precision'
    return 'text'


def write_table(cur, schema, name, frame):
    table = sql.Identifier(schema, name)
    definitions = [sql.SQL('{} {}').format(sql.Identifier(col), sql.SQL(pg_type(dtype)))
                   for col, dtype in frame.dtypes.items()]
    cur.execute(sql.SQL('CREATE TABLE {} ({})').format(table, sql.SQL(', ').join(definitions)))
    with cur.copy(sql.SQL('COPY {} FROM STDIN').format(table)) as copy:
        for row in frame.itertuples(index=False, name=None):
            copy.write_row(tuple(None if pd.isna(value) else value.to_pydatetime()
                                 if isinstance(value, pd.Timestamp) else value for value in row))
    cur.execute(sql.SQL('SELECT COUNT(*) FROM {}').format(table))
    if cur.fetchone()[0] != len(frame):
        raise RuntimeError(f'Row count mismatch: {name}')


def main():
    settings = connection_settings()
    if settings['dbname'] != 'analyst_agent':
        raise ValueError('This loader is intended only for the dedicated analyst_agent database.')
    sources = load_sources()
    fact = order_fact(sources)
    tables = warehouse_tables(sources, fact)
    password = getpass('PostgreSQL postgres password (not saved): ')
    passwords = {role: secrets.token_urlsafe(32) for role in ROLES}
    with psycopg.connect(**settings, user='postgres', password=password, connect_timeout=5) as db:
        with db.cursor() as cur:
            # Never drop an existing schema or reset a login without explicit manual review.
            cur.execute("SELECT nspname FROM pg_namespace WHERE nspname IN ('analyst_data', 'analyst_raw')")
            if cur.fetchall():
                raise RuntimeError('Warehouse schemas already exist. No changes made; use the existing warehouse.')
            cur.execute('SELECT rolname FROM pg_roles WHERE rolname = ANY(%s)', (list(ROLES),))
            if cur.fetchall():
                raise RuntimeError('Reader roles already exist. No changes made; review existing roles first.')
            cur.execute('REVOKE TEMPORARY ON DATABASE analyst_agent FROM PUBLIC')
            cur.execute('REVOKE CREATE ON SCHEMA public FROM PUBLIC')
            cur.execute('CREATE SCHEMA analyst_raw')
            cur.execute('CREATE SCHEMA analyst_data')
            cur.execute('REVOKE ALL ON SCHEMA analyst_raw, analyst_data FROM PUBLIC')
            for name, frame in tables.items():
                write_table(cur, 'analyst_data' if name == 'order_fact' else 'analyst_raw', name, frame)
            for role, secret in passwords.items():
                ident = sql.Identifier(role)
                cur.execute(sql.SQL('CREATE ROLE {} LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOREPLICATION NOBYPASSRLS PASSWORD {}').format(ident, sql.Literal(secret)))
                cur.execute(sql.SQL('ALTER ROLE {} IN DATABASE analyst_agent SET default_transaction_read_only = on').format(ident))
                cur.execute(sql.SQL('GRANT CONNECT ON DATABASE analyst_agent TO {}').format(ident))
                cur.execute(sql.SQL('GRANT USAGE ON SCHEMA analyst_data TO {}').format(ident))
                cur.execute(sql.SQL('GRANT SELECT ON analyst_data.order_fact TO {}').format(ident))
            cur.execute('CREATE INDEX order_fact_region_month_idx ON analyst_data.order_fact (region, month)')
            cur.execute('CREATE INDEX order_fact_state_idx ON analyst_data.order_fact (customer_state)')
            cur.execute('ALTER TABLE analyst_data.order_fact ENABLE ROW LEVEL SECURITY')
            cur.execute('ALTER TABLE analyst_data.order_fact FORCE ROW LEVEL SECURITY')
            cur.execute('CREATE POLICY full_analyst ON analyst_data.order_fact FOR SELECT TO analyst_agent_reader USING (true)')
            cur.execute("CREATE POLICY south_only ON analyst_data.order_fact FOR SELECT TO analyst_agent_south USING (region = 'South')")
            cur.execute('ANALYZE analyst_data.order_fact')
    env = ROOT / '.env'
    env.touch(exist_ok=True)
    for key, value in {'PGHOST': settings['host'], 'PGPORT': settings['port'], 'PGDATABASE': settings['dbname'],
                       'PGUSER': 'analyst_agent_reader', 'PGPASSWORD': passwords['analyst_agent_reader'],
                       'PG_SOUTH_PASSWORD': passwords['analyst_agent_south']}.items():
        set_key(str(env), key, value)
    print(f'Loaded {len(tables)} tables; {len(fact):,} orders. Reader credentials saved locally in .env.')


if __name__ == '__main__':
    main()
