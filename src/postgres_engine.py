"""Read-only access to the governed PostgreSQL order fact."""
import os
from pathlib import Path

import pandas as pd
import psycopg
from dotenv import load_dotenv
from psycopg import sql

from src.sql_engine import validate_read_only_sql, UnsafeSQLError
from src.warehouse import ROOT

ROLES = {'analyst_agent_reader': 'Analyst', 'analyst_agent_south': 'South manager'}


def connection_settings():
    load_dotenv(ROOT / '.env')
    return dict(host=os.getenv('PGHOST', 'localhost'), port=os.getenv('PGPORT', '5432'),
                dbname=os.getenv('PGDATABASE', 'analyst_agent'))


class PostgresEngine:
    table_names = {'order_fact', 'category_sales', 'product_category'}

    def __init__(self, user=None, password=None):
        settings = connection_settings()
        self.user = user or os.getenv('PGUSER', '')
        if self.user not in ROLES:
            raise ValueError('Configure a dedicated analyst_agent_reader or analyst_agent_south login in .env.')
        self.role = ROLES[self.user]
        self.settings = dict(settings, user=self.user,
                             password=password if password is not None else os.getenv('PGPASSWORD', ''),
                             connect_timeout=5)
        if not self.settings['password']:
            raise ValueError('Missing PostgreSQL reader password.')

    def execute(self, query, max_rows=10000):
        if not 1 <= max_rows <= 10000:
            raise ValueError('max_rows must be between 1 and 10000')
        checked = validate_read_only_sql(query, self.table_names, dialect='postgres', restricted_functions=True)
        with psycopg.connect(**self.settings) as db:
            db.read_only = True
            with db.cursor() as cur:
                cur.execute('SET LOCAL statement_timeout = 15000')
                cur.execute('SET LOCAL lock_timeout = 3000')
                cur.execute('SET LOCAL search_path = pg_catalog, analyst_data')
                cur.execute('SET LOCAL row_security = on')
                cur.execute(sql.SQL('SELECT * FROM ({}) AS result_limit LIMIT {}').format(
                    sql.SQL(checked.normalized_sql), sql.Literal(max_rows + 1)))
                rows = cur.fetchall()
                if len(rows) > max_rows:
                    raise ValueError('Result exceeds row limit; aggregate or narrow the question.')
                return pd.DataFrame(rows, columns=[col.name for col in cur.description])

    def close(self):
        # Each query owns its own connection and transaction.
        pass
