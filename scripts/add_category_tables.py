"""Add two governed tables to the existing database; never reset credentials."""
from getpass import getpass
from pathlib import Path
import sys

import psycopg

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.build_postgres import write_table
from src.category_analysis import category_data
from src.postgres_engine import connection_settings
from src.warehouse import load_sources


def main():
    settings = connection_settings()
    if settings['dbname'] != 'analyst_agent':
        raise ValueError('Use the dedicated analyst_agent database.')
    sales, categories, _ = category_data(load_sources())
    with psycopg.connect(**settings, user='postgres', password=getpass('PostgreSQL postgres password: ')) as db:
        with db.cursor() as cur:
            cur.execute("SELECT to_regclass('analyst_data.category_sales'), to_regclass('analyst_data.product_category')")
            existing = cur.fetchone()
            if any(existing):
                raise RuntimeError('Category tables already exist or are partially present; no changes made.')
            write_table(cur, 'analyst_data', 'product_category', categories)
            write_table(cur, 'analyst_data', 'category_sales', sales)
            cur.execute('ALTER TABLE analyst_data.product_category ADD PRIMARY KEY (category_key)')
            cur.execute('ALTER TABLE analyst_data.category_sales ADD FOREIGN KEY (category_key) REFERENCES analyst_data.product_category(category_key)')
            cur.execute('CREATE INDEX category_sales_scope ON analyst_data.category_sales (region, customer_state, month)')
            cur.execute('ALTER TABLE analyst_data.category_sales ENABLE ROW LEVEL SECURITY')
            cur.execute('ALTER TABLE analyst_data.category_sales FORCE ROW LEVEL SECURITY')
            cur.execute('CREATE POLICY category_analyst ON analyst_data.category_sales FOR SELECT TO analyst_agent_reader USING (true)')
            cur.execute("CREATE POLICY category_south ON analyst_data.category_sales FOR SELECT TO analyst_agent_south USING (region = 'South')")
            cur.execute('REVOKE ALL ON analyst_data.category_sales, analyst_data.product_category FROM PUBLIC')
            cur.execute('GRANT SELECT ON analyst_data.category_sales, analyst_data.product_category TO analyst_agent_reader, analyst_agent_south')
            cur.execute('ANALYZE analyst_data.category_sales')
    print(f'Added 2 governed tables: {len(sales):,} category-state-month rows; {len(categories):,} category keys.')


if __name__ == '__main__':
    main()
