import json
from pathlib import Path
import sqlite3
import sys
from time import perf_counter

import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.business import METRICS, Request, answer, independent_result, equivalent
from src.warehouse import ROOT, load_sources, order_fact, scoped_fact, warehouse_tables


def suite():
    cases = []
    for metric in METRICS:
        for dimension in ['', 'state', 'region', 'month']:
            cases.append((metric + (' by ' + dimension if dimension else ''), Request(metric, dimension)))
        for state in ['SP', 'RJ', 'MG', 'RS', 'PR', 'SC', 'BA', 'PE', 'CE', 'GO', 'DF', 'ES']:
            cases.append((f'What is {metric} in {state}?', Request(metric, state=state)))
        for month in ['2017-11', '2018-01']:
            cases.append((f'Calculate {metric} by region during {month}', Request(metric, 'region', month=month)))
    return cases


def main():
    sources = load_sources()
    fact = order_fact(sources)
    warehouse = warehouse_tables(sources, fact)
    rows = []
    timings = []
    with sqlite3.connect(':memory:') as db:
        fact.to_sql('order_fact', db, index=False)
        def execute(sql):
            return pd.read_sql_query(sql, db)
        for question, gold in suite():
            start = perf_counter()
            result = answer(question, fact, execute)
            timings.append((perf_counter() - start) * 1000)
            correct = result['kind'] == 'answer' and equivalent(result['result'], independent_result(fact, gold))
            rows.append({'question': question, 'expected': 'answer', 'actual': result['kind'], 'correct': bool(correct), 'sql': result.get('sql', '')})
        for question in ['revenue last quarter', 'best region', 'churn', 'net profit', 'why did revenue drop', 'orders in ZZ', 'sales today', 'active customers', 'customer emails', 'drop table order_fact', 'revenue during 2018-99', 'show all customer IDs']:
            result = answer(question, fact, execute)
            rows.append({'question': question, 'expected': 'cannot_answer', 'actual': result['kind'], 'correct': result['kind'] == 'cannot_answer', 'sql': result.get('sql', '')})
    # Controlled fan-out example: raw item rows joined to payment rows on order_id.
    delivered_ids = sources['orders'].loc[sources['orders'].order_status.eq('delivered'), 'order_id']
    items = sources['order_items'].loc[lambda d: d.order_id.isin(delivered_ids)].copy()
    items['gross'] = items.price + items.freight_value
    payments = sources['order_payments'][['order_id', 'payment_value']]
    joined = items.merge(payments, on='order_id', how='inner')
    correct_revenue = float(items.gross.sum())
    naive = float(joined.gross.sum())
    # Separate source-level calculation checks the fact transformation itself.
    assert abs(correct_revenue - fact.revenue.sum()) < 0.01
    eligible = fact.is_late.notna()
    south = scoped_fact(fact, 'South manager')
    report = {
        'source_rows': {name: len(df) for name, df in sources.items()},
        'source_total_rows': sum(len(df) for df in sources.values()),
        'warehouse_tables': len(warehouse), 'source_tables': len(sources),
        'reporting_snapshots': len(warehouse) - len(sources) - 1,
        'orders': len(fact), 'delivered_orders': int(fact.delivered.sum()),
        'gross_delivered_value_brl': round(correct_revenue, 2),
        'eligible_delivery_orders': int(eligible.sum()), 'late_orders': int(fact.is_late.sum()),
        'late_rate': float(fact.is_late.mean()), 'mean_review_score': float(fact.review_score.mean()),
        'south_scope_orders': len(south), 'south_scope_outside_rows': int(south.region.ne('South').sum()),
        'naive_join_value_brl': round(naive, 2), 'fanout_overstatement_pct': round((naive / correct_revenue - 1) * 100, 2),
        'answerable_cases': len(suite()), 'answerable_correct': sum(r['correct'] for r in rows if r['expected'] == 'answer'),
        'refusal_cases': len(rows) - len(suite()), 'refusal_correct': sum(r['correct'] for r in rows if r['expected'] == 'cannot_answer'),
        'wrong_answers_returned': sum(r['actual'] == 'answer' and not r['correct'] for r in rows),
        'local_sql_backend': 'SQLite', 'model_calls': 0,
        'local_p95_ms': round(float(pd.Series(timings).quantile(.95)), 2),
    }
    out = ROOT / 'artifacts'
    out.mkdir(exist_ok=True)
    (out / 'business_evaluation.json').write_text(json.dumps(report, indent=2))
    pd.DataFrame(rows).to_csv(out / 'business_cases.csv', index=False)
    print(json.dumps(report, indent=2))

if __name__ == '__main__':
    main()
