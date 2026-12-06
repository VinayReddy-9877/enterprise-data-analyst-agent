"""Re-execute saved benchmark SQL locally. No model requests are made."""
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.evaluate_business import suite
from src.business import independent_result, equivalent
from src.evaluation_compare import compare_results
from src.sql_engine import DuckDBEngine
from src.warehouse import ROOT, load_sources, order_fact, warehouse_tables


def main():
    path = ROOT / 'artifacts/gemini_cases.csv'
    if not path.is_file():
        raise SystemExit('No saved Gemini cases found. Expected artifacts/gemini_cases.csv')
    saved = pd.read_csv(path, keep_default_na=False)
    cases = dict(suite())
    sources = load_sources()
    fact = order_fact(sources)
    engine = DuckDBEngine()
    engine.register_tables(warehouse_tables(sources, fact))
    records = []
    try:
        for row in saved.itertuples(index=False):
            expected = independent_result(fact, cases[row.question])
            record = {'stage': row.stage, 'question': row.question, 'original_status': row.status,
                      'sql': row.sql, 'old_value_match': False, 'value_match': False,
                      'correct_original_return': False, 'wrong_original_return': False,
                      'expected_preview': expected.head(3).to_json(orient='records'),
                      'actual_preview': '', 'error': ''}
            if row.sql and row.status in ('returned', 'withheld'):
                try:
                    actual = engine.execute(row.sql)
                    record['actual_preview'] = actual.head(3).to_json(orient='records')
                    record['old_value_match'] = equivalent(actual, expected)
                    record['value_match'] = compare_results(actual, expected)
                except Exception as exc:
                    record['error'] = f'{type(exc).__name__}: {exc}'
            record['correct_original_return'] = row.status == 'returned' and record['value_match']
            record['wrong_original_return'] = row.status == 'returned' and not record['value_match']
            records.append(record)
    finally:
        engine.close()
    result = pd.DataFrame(records)
    result.to_csv(ROOT / 'artifacts/gemini_recheck.csv', index=False)
    summary = result.groupby('stage').agg(cases=('question', 'size'),
        old_value_matches=('old_value_match', 'sum'), value_matches=('value_match', 'sum'),
        correct_original_returns=('correct_original_return', 'sum'),
        wrong_original_returns=('wrong_original_return', 'sum'))
    print(summary.to_string())
    print('\nPer-question results:')
    print(result[['stage', 'question', 'original_status', 'value_match', 'expected_preview', 'actual_preview', 'error']].to_string(index=False))
    print('\nModel calls: 0. Original logs unchanged. Withheld SQL that matches is not counted as an original returned answer.')


if __name__ == '__main__':
    main()
