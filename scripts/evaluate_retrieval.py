import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.category_analysis import category_data
from src.schema_retrieval import retrieve_schema_context
from src.warehouse import ROOT, load_sources, order_fact, warehouse_tables

# Gold columns are explicit; alternative valid sources are not counted here.
CASES = [
    ('monthly delivered order value', [('order_fact', 'revenue'), ('order_fact', 'month')]),
    ('late shipment rate by customer state', [('order_fact', 'is_late'), ('order_fact', 'customer_state')]),
    ('average delivery duration in days', [('order_fact', 'delivery_days')]),
    ('review rating by region', [('order_fact', 'review_score'), ('order_fact', 'region')]),
    ('number of delivered orders', [('order_fact', 'delivered')]),
    ('purchase timestamp of orders', [('orders', 'order_purchase_timestamp')]),
    ('payment method and installments', [('order_payments', 'payment_type'), ('order_payments', 'payment_installments')]),
    ('product weight and length', [('products', 'product_weight_g'), ('products', 'product_length_cm')]),
    ('seller city and state', [('sellers', 'seller_city'), ('sellers', 'seller_state')]),
    ('customer unique identifier', [('customers', 'customer_unique_id')]),
    ('latitude and longitude of zip code', [('geolocation', 'geolocation_lat'), ('geolocation', 'geolocation_lng')]),
    ('item freight charge', [('order_items', 'freight_value')]),
    ('item shipping deadline', [('order_items', 'shipping_limit_date')]),
    ('review answer timestamp', [('order_reviews', 'review_answer_timestamp')]),
    ('English product category translation', [('category_translation', 'product_category_name_english')]),
    ('product category revenue and category label', [('category_sales', 'revenue'), ('product_category', 'category')]),
    ('number of items sold by category', [('category_sales', 'items_sold'), ('product_category', 'category')]),
    ('category sales by month', [('category_sales', 'month'), ('category_sales', 'category_key')]),
    ('order cancellation status', [('orders', 'order_status')]),
    ('estimated order delivery date', [('orders', 'order_estimated_delivery_date')]),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--lexical-only', action='store_true')
    args = parser.parse_args()
    sources = load_sources()
    tables = warehouse_tables(sources, order_fact(sources))
    tables['category_sales'], tables['product_category'], _ = category_data(sources)
    catalog = pd.DataFrame([
        {'table': table, 'column': col, 'dtype': str(dtype), 'sample_values': ''}
        for table, frame in tables.items() for col, dtype in frame.dtypes.items()
    ])
    available = set(zip(catalog.table, catalog.column))
    records = []
    for mode in (['lexical'] if args.lexical_only else ['lexical', 'hybrid']):
        for question, gold in CASES:
            if not set(gold) <= available:
                raise ValueError(f'Missing benchmark column: {gold}')
            start = perf_counter()
            selected = retrieve_schema_context(question, catalog, 14, dense=mode == 'hybrid')
            ranked = list(zip(selected.table, selected.column))
            hits = set(gold) & set(ranked)
            rank = next((i for i, key in enumerate(ranked, 1) if key in gold), None)
            records.append(dict(mode=mode, question=question, recall_at_14=len(hits)/len(gold),
                                all_gold_retrieved=len(hits)==len(gold), mrr_at_14=1/rank if rank else 0,
                                latency_ms=(perf_counter()-start)*1000))
    frame = pd.DataFrame(records)
    output = ROOT / 'artifacts'
    output.mkdir(exist_ok=True)
    frame.to_csv(output / 'schema_retrieval_cases.csv', index=False)
    summary = frame.groupby('mode').agg(cases=('question','size'), recall_at_14=('recall_at_14','mean'),
                                        all_gold_rate=('all_gold_retrieved','mean'), mrr_at_14=('mrr_at_14','mean'),
                                        p95_ms=('latency_ms',lambda x: x.quantile(.95)))
    summary.to_csv(output / 'schema_retrieval_summary.csv')
    print(f'{len(tables)} tables; {len(catalog)} schema columns; no Gemini calls')
    print(summary.to_string())
    print('Latency includes initial model loading. Gold columns are a project-specific reference, not all valid alternatives.')


if __name__ == '__main__':
    main()
