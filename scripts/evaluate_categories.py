import json
import os
from pathlib import Path
import sys
from time import perf_counter

import pandas as pd
import psycopg

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.category_analysis import answer_category, category_data, interpret_category, expected_category
from src.postgres_engine import PostgresEngine, connection_settings
from src.warehouse import ROOT, load_sources


def main():
    connection_settings()
    sales, categories, items = category_data(load_sources())
    readers = [PostgresEngine('analyst_agent_reader', os.getenv('PGPASSWORD')), PostgresEngine('analyst_agent_south', os.getenv('PG_SOUTH_PASSWORD'))]
    cases, checks = [], {}
    for engine in readers:
        for metric in ('revenue', 'items sold'):
            for scope in ('', ' in RS', ' in SP', ' during 2018-01'):
                question = metric + ' by category' + scope
                start = perf_counter()
                result = answer_category(question, items, engine.execute, engine.role)
                expected = expected_category(interpret_category(question), items, engine.role)
                correct = result['kind'] == ('cannot_answer' if expected.empty else 'answer')
                # An empty expected scope must also yield zero rows, not a verification failure.
                if expected.empty:
                    correct = correct and engine.execute(result['sql']).empty
                cases.append({'role': engine.role, 'question': question, 'correct': bool(correct), 'ms': round((perf_counter()-start)*1000, 2)})
        with psycopg.connect(**engine.settings) as db:
            count = db.execute("SELECT COUNT(*) FROM analyst_data.category_sales WHERE region <> 'South'").fetchone()[0]
            checks[engine.role + ':scope'] = count == (0 if engine.role == 'South manager' else int(sales.region.ne('South').sum()))
            for name, query in [('write', 'DELETE FROM analyst_data.category_sales WHERE false'), ('raw', 'SELECT * FROM analyst_raw.customers LIMIT 1')]:
                try:
                    db.execute(query)
                except (psycopg.errors.InsufficientPrivilege, psycopg.errors.ReadOnlySqlTransaction):
                    checks[engine.role + ':' + name] = True
                else:
                    checks[engine.role + ':' + name] = False
                finally:
                    db.rollback()
    report = {'cases': len(cases), 'correct': sum(c['correct'] for c in cases), 'governance': checks, 'p95_ms': round(float(pd.Series([c['ms'] for c in cases]).quantile(.95)), 2), 'model_calls': 0}
    (ROOT / 'artifacts').mkdir(exist_ok=True)
    pd.DataFrame(cases).to_csv(ROOT / 'artifacts/category_cases.csv', index=False)
    (ROOT / 'artifacts/category_evaluation.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    if not all(c['correct'] for c in cases) or not all(checks.values()):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
