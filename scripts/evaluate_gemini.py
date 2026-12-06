"""Paid evaluation. Start with a small sample; no API calls unless explicitly requested."""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.evaluate_business import suite
from src.business import METRICS, independent_result, interpret
from src.evaluation_compare import compare_results
from src.llm_agent import generate_sql
from src.schema_retrieval import retrieve_schema_context, context_to_text, join_context
from src.sql_engine import DuckDBEngine, UnsafeSQLError
from src.warehouse import ROOT, load_sources, order_fact, warehouse_tables


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--limit', type=int, default=12)
    parser.add_argument('--run', action='store_true', help='Consent to paid Gemini requests')
    args = parser.parse_args()
    if not args.run or not 1 <= args.limit <= len(suite()):
        parser.error('Use --run and a limit between 1 and 108. Each case can make up to seven API calls across five configurations.')
    sources = load_sources()
    fact = order_fact(sources)
    # Full-schema benchmark is offline and uses public data only; it is not the role-scoped UI.
    tables = warehouse_tables(sources, fact)
    engine = DuckDBEngine()
    engine.register_tables(tables)
    catalog = pd.DataFrame([{'table': name, 'column': col, 'dtype': str(dtype),
                             'missing_pct': 0, 'cardinality': 0, 'sample_values': ''}
                            for name, frame in tables.items() for col, dtype in frame.dtypes.items()])
    # Do not report placeholder missing/cardinality stats in the model context.
    def schema_text(selected):
        return '\n'.join(f'{r.table}.{r.column} ({r.dtype})' for r in selected.itertuples())
    semantic = '\n'.join(f'{name}: {m["sql"]} FROM order_fact; {m["description"]}' for name, m in METRICS.items())
    cases = suite()
    # Spread sample across the full suite rather than taking one metric only.
    indexes = [i * len(cases) // args.limit for i in range(args.limit)]
    records = []
    for stage in range(5):
        for index in indexes:
            question, gold = cases[index]
            expected = independent_result(fact, gold)
            selected = retrieve_schema_context(question, catalog, top_k=45)
            schema = schema_text(catalog if stage == 0 else selected)
            if stage >= 1:
                schema += '\n' + join_context(catalog, selected)
            if stage >= 2:
                schema += '\n' + schema_text(catalog[catalog.table.eq('order_fact')])
            calls = []
            sql = ''
            status = 'error'
            correct = False
            start = perf_counter()
            try:
                for attempt in range(2 if stage >= 3 else 1):
                    try:
                        generated = generate_sql(question if attempt == 0 else question + '\nPrior execution failed; correct the SQL without changing intent.', schema, semantic if stage >= 2 else '', usage=calls)
                        if not generated.can_answer:
                            status = 'withheld'
                            break
                        sql = generated.sql
                        result = engine.execute(sql)
                        correct = compare_results(result, expected)
                        status = 'returned'
                        if stage == 4:
                            request = interpret(question)
                            if request is None or not compare_results(result, independent_result(fact, request)):
                                status = 'withheld'
                                correct = False
                        break
                    except UnsafeSQLError:
                        status = 'blocked'
                        break
                    except Exception:
                        if attempt == (1 if stage >= 3 else 0):
                            raise
            except Exception as exc:
                print(f'{stage} {index}: {type(exc).__name__}: {str(exc)[:120]}')
            records.append({'stage': stage, 'question': question, 'sql': sql, 'status': status,
                            'correct_returned': bool(correct and status == 'returned'),
                            'wrong_returned': bool(not correct and status == 'returned'),
                            'latency_ms': round((perf_counter()-start)*1000, 2), 'usage': json.dumps(calls)})
            pd.DataFrame(records).to_csv(ROOT / 'artifacts/gemini_cases.csv', index=False)
    engine.close()
    result = pd.DataFrame(records)
    summary = result.groupby('stage').agg(cases=('question','size'), execution_accuracy=('correct_returned','mean'), wrong_returned_rate=('wrong_returned','mean'), p95_ms=('latency_ms',lambda x:x.quantile(.95)))
    summary.to_csv(ROOT / 'artifacts/gemini_ablation.csv')
    print(summary)
    print('Token usage is saved per case; convert to cost using the actual model pricing. Wrong-returned rate is not a calibrated confidence score.')

if __name__ == '__main__':
    main()
