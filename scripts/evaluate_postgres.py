"""Compare PostgreSQL results to independent pandas metrics and test database grants."""
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import pandas as pd
import psycopg

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.evaluate_business import suite
from src.business import answer, equivalent, independent_result
from src.postgres_engine import PostgresEngine, connection_settings
from src.sql_engine import UnsafeSQLError
from src.warehouse import ROOT, load_sources, order_fact, scoped_fact


def main():
    connection_settings()
    fact = order_fact(load_sources())
    reader = PostgresEngine('analyst_agent_reader', os.getenv('PGPASSWORD'))
    south = PostgresEngine('analyst_agent_south', os.getenv('PG_SOUTH_PASSWORD'))
    # PGPASSWORD must refer to the default reader for this two-role evaluation.
    if os.getenv('PGUSER') != 'analyst_agent_reader' or not os.getenv('PG_SOUTH_PASSWORD'):
        raise ValueError('Use the default reader and both generated passwords in .env for evaluation.')
    cases = []
    for question, gold in suite():
        start = perf_counter()
        result = answer(question, fact, reader.execute)
        correct = result['kind'] == 'answer' and equivalent(result['result'], independent_result(fact, gold))
        cases.append({'question': question, 'correct': bool(correct), 'status': result['kind'],
                      'ms': round((perf_counter()-start)*1000, 2)})
    checks = {}
    for engine in (reader, south):
        expected = scoped_fact(fact, engine.role)
        checks[engine.user + ':row_count'] = int(engine.execute('SELECT COUNT(*) AS value FROM order_fact').iloc[0,0]) == len(expected)
        for name, query in {'raw_table': 'SELECT * FROM analyst_raw.customers LIMIT 1',
                            'write': 'DELETE FROM analyst_data.order_fact WHERE false',
                            'missing_column': 'SELECT customer_id FROM analyst_data.order_fact LIMIT 1'}.items():
            # Direct connection: these checks bypass application SQL validation.
            with psycopg.connect(**engine.settings) as db:
                try:
                    db.execute(query)
                except (psycopg.errors.InsufficientPrivilege, psycopg.errors.ReadOnlySqlTransaction,
                        psycopg.errors.UndefinedColumn):
                    checks[f'{engine.user}:{name}'] = True
                else:
                    checks[f'{engine.user}:{name}'] = False
                finally:
                    db.rollback()
    checks['south:no_other_regions'] = int(south.execute("SELECT COUNT(*) AS value FROM order_fact WHERE region <> 'South'").iloc[0,0]) == 0
    for query in ['DROP TABLE order_fact', 'SELECT * FROM customers', 'SELECT pg_sleep(10)', 'SELECT current_setting(\'server_version\')', 'SELECT * FROM pg_catalog.pg_roles']:
        try:
            reader.execute(query)
        except UnsafeSQLError:
            checks['parser:' + query] = True
        else:
            checks['parser:' + query] = False
    report = {'metric_cases': len(cases), 'metric_correct': sum(c['correct'] for c in cases),
              'p95_ms': round(float(pd.Series([c['ms'] for c in cases]).quantile(.95)), 2),
              'governance_checks': checks, 'governance_passed': sum(checks.values()),
              'governance_total': len(checks), 'model_calls': 0}
    (ROOT / 'artifacts').mkdir(exist_ok=True)
    (ROOT / 'artifacts/postgres_evaluation.json').write_text(json.dumps(report, indent=2))
    pd.DataFrame(cases).to_csv(ROOT / 'artifacts/postgres_cases.csv', index=False)
    print(json.dumps(report, indent=2))
    if not all(c['correct'] for c in cases) or not all(checks.values()):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
