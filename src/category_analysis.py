"""Product-category analysis at item grain, without exposing customer identifiers."""
import re

import pandas as pd

from src.warehouse import REGIONS
from src.business import equivalent

TABLES = {'category_sales', 'product_category'}
JOIN = 'category_sales.category_key = product_category.category_key'
METRICS = {'revenue': 'revenue', 'items sold': 'items_sold'}
STATES = {state: region for region, states in REGIONS.items() for state in states}


def category_data(sources):
    products = sources['products'][['product_id', 'product_category_name']]
    translations = sources['category_translation']
    orders = sources['orders'][['order_id', 'customer_id', 'order_status', 'order_purchase_timestamp']]
    customers = sources['customers'][['customer_id', 'customer_state']]
    orders = orders.loc[orders.order_status.eq('delivered')].merge(customers, on='customer_id', validate='many_to_one')
    items = sources['order_items'].merge(orders, on='order_id', validate='many_to_one')
    items = items.merge(products, on='product_id', how='left', validate='many_to_one')
    items = items.merge(translations, on='product_category_name', how='left', validate='many_to_one')
    items['category_key'] = items.product_category_name.fillna('__unknown__')
    items['category'] = items.product_category_name_english.fillna(items.category_key).replace('__unknown__', 'Unknown')
    items['region'] = items.customer_state.map(STATES)
    items['month'] = pd.to_datetime(items.order_purchase_timestamp).dt.strftime('%Y-%m')
    items['revenue'] = items.price + items.freight_value
    items['items_sold'] = 1
    categories = items[['category_key', 'category']].drop_duplicates()
    if not categories.category_key.is_unique:
        raise ValueError('Category key has conflicting labels')
    sales = items.groupby(['category_key', 'customer_state', 'region', 'month'], as_index=False, dropna=False).agg(
        revenue=('revenue', 'sum'), items_sold=('items_sold', 'sum'))
    return sales, categories, items[['category', 'customer_state', 'region', 'month', 'revenue', 'items_sold']]


def interpret_category(question):
    text = ' '.join(question.lower().strip().rstrip('?.').split())
    text = re.sub(r'^(show(?: me)?|what is|calculate) (?:the )?(?:total )?', '', text)
    text = re.sub(r'^which (?:product )?category has the highest (revenue|items sold)$', r'\1 by category', text)
    match = re.fullmatch(r'(revenue|items sold) by (?:product )?category(?: in ([a-z]{2}))?(?: during (20\d{2}-(?:0[1-9]|1[0-2])))?', text)
    if not match:
        return None
    metric, state, month = match.groups(default='')
    state = state.upper()
    if state and state not in STATES:
        return None
    return metric, state, month


def category_sql(request):
    metric, state, month = request
    column = METRICS[metric]
    query = f'SELECT product_category.category AS category, SUM(category_sales.{column}) AS value FROM category_sales JOIN product_category ON {JOIN}'
    filters = []
    if state:
        if state not in STATES:
            raise ValueError('Unknown state')
        filters.append(f"category_sales.customer_state = '{state}'")
    if month:
        if not re.fullmatch(r'20\d{2}-(0[1-9]|1[0-2])', month):
            raise ValueError('Invalid month')
        filters.append(f"category_sales.month = '{month}'")
    if filters:
        query += ' WHERE ' + ' AND '.join(filters)
    return query + ' GROUP BY product_category.category ORDER BY product_category.category'


def expected_category(request, items, role):
    metric, state, month = request
    if role == 'South manager':
        items = items.loc[items.region.eq('South')]
    elif role != 'Analyst':
        raise ValueError('Unknown role')
    if state:
        items = items.loc[items.customer_state.eq(state)]
    if month:
        items = items.loc[items.month.eq(month)]
    return items.groupby('category', as_index=False)[METRICS[metric]].sum().rename(columns={METRICS[metric]: 'value'})


def answer_category(question, items, execute, role):
    request = interpret_category(question)
    if request is None:
        return None
    query = category_sql(request)
    result = execute(query)
    expected = expected_category(request, items, role)
    # PostgreSQL and pandas may use different text collation rules.
    result = result.sort_values('category').reset_index(drop=True)
    expected = expected.sort_values('category').reset_index(drop=True)
    if not equivalent(result, expected) or result.empty:
        return {'kind': 'cannot_answer', 'message': 'No matching data or independent category check failed.', 'sql': query}
    best = result.loc[result.value.idxmax()]
    metric = request[0]
    value = f'R${best.value:,.2f}' if metric == 'revenue' else f'{best.value:,.0f}'
    definition = 'Delivered item price plus freight (BRL).' if metric == 'revenue' else 'Number of delivered order items, not distinct orders.'
    return {'kind': 'answer', 'sql': query, 'result': result,
            'answer': f'Highest {metric}: {best.category} ({value}).',
            'evidence': ['SQL category totals match independent item-level pandas totals.'],
            'caveat': definition, 'next_step': 'Compare categories in another state or month.',
            'schema_context': JOIN + ' (many-to-one; category key is unique)',
            'semantic_context': definition, 'verification': 'matched'}
