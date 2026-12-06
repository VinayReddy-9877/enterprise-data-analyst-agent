from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data' / 'raw' / 'olist'
REGIONS = {
    'South': {'PR', 'RS', 'SC'}, 'Southeast': {'ES', 'MG', 'RJ', 'SP'},
    'North': {'AC', 'AM', 'AP', 'PA', 'RO', 'RR', 'TO'},
    'Northeast': {'AL', 'BA', 'CE', 'MA', 'PB', 'PE', 'PI', 'RN', 'SE'},
    'Central-West': {'DF', 'GO', 'MS', 'MT'},
}


def load_sources(path=RAW):
    names = ['orders', 'order_items', 'order_payments', 'order_reviews',
             'customers', 'sellers', 'products', 'geolocation']
    tables = {name: pd.read_csv(path / f'olist_{name}_dataset.csv') for name in names}
    tables['category_translation'] = pd.read_csv(path / 'product_category_name_translation.csv')
    return tables


def order_fact(tables):
    orders = tables['orders'].copy()
    items = tables['order_items'].assign(gross=lambda d: d.price + d.freight_value)
    item_totals = items.groupby('order_id').agg(order_value=('gross', 'sum'), item_count=('order_item_id', 'size'))
    payments = tables['order_payments'].groupby('order_id').payment_value.sum().rename('payment_value')
    reviews = (tables['order_reviews'].sort_values(['review_answer_timestamp', 'review_id'])
               .drop_duplicates('order_id', keep='last').set_index('order_id').review_score)
    customers = tables['customers'][['customer_id', 'customer_state']]
    fact = (orders.merge(customers, on='customer_id', validate='many_to_one')
            .join(item_totals, on='order_id', validate='one_to_one')
            .join(payments, on='order_id', validate='one_to_one')
            .join(reviews, on='order_id', validate='one_to_one'))
    for col in ['order_purchase_timestamp', 'order_delivered_customer_date', 'order_estimated_delivery_date']:
        fact[col] = pd.to_datetime(fact[col], errors='coerce')
    actual = fact.order_delivered_customer_date
    expected = fact.order_estimated_delivery_date
    eligible = fact.order_status.eq('delivered') & actual.notna() & expected.notna()
    fact['is_late'] = (actual > expected).astype(float).where(eligible)
    fact['delivery_days'] = (actual - fact.order_purchase_timestamp).dt.total_seconds().div(86400).where(eligible)
    fact['region'] = fact.customer_state.map({state: region for region, states in REGIONS.items() for state in states})
    fact['month'] = fact.order_purchase_timestamp.dt.strftime('%Y-%m')
    fact['revenue'] = fact.order_value.where(fact.order_status.eq('delivered'))
    fact['delivered'] = fact.order_status.eq('delivered').astype(int)
    # IDs, exact addresses and review text are not exposed to the managed workspace.
    columns = ['order_status', 'customer_state', 'region', 'month', 'order_purchase_timestamp',
               'order_value', 'payment_value', 'item_count', 'review_score', 'is_late',
               'delivery_days', 'revenue', 'delivered']
    assert len(fact) == len(orders) and fact.order_id.is_unique
    return fact[columns].copy()


def scoped_fact(fact, role):
    if role == 'Analyst':
        return fact.copy()
    if role == 'South manager':
        return fact.loc[fact.region.eq('South')].copy()
    raise ValueError('Unknown workspace role')


def warehouse_tables(sources, fact):
    tables = dict(sources, order_fact=fact)
    # Historical reporting snapshots provide real schema-search distractors.
    for state, rows in fact.groupby('customer_state'):
        tables[f'state_{state.lower()}_summary'] = summarize(rows, 'month')
    for month, rows in fact.groupby('month'):
        tables[f'month_{month.replace("-", "_")}_summary'] = summarize(rows, 'customer_state')
    return tables


def summarize(frame, dimension):
    return frame.groupby(dimension, as_index=False).agg(
        orders=('delivered', 'size'), delivered_orders=('delivered', 'sum'),
        gross_delivered_value=('revenue', 'sum'), late_rate=('is_late', 'mean'))
