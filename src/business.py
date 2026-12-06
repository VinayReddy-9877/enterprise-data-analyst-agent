import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.warehouse import REGIONS

ROOT = Path(__file__).resolve().parents[1]

METRICS = yaml.safe_load(
    (ROOT / 'config/business_metrics.yml').read_text()
)['metrics']

DIMENSIONS = {
    'state': 'customer_state',
    'region': 'region',
    'month': 'month'
}

@dataclass(frozen=True)
class Request:
    metric: str
    dimension: str = ''
    state: str = ''
    month: str = ''

def interpret(question):
    text = ' '.join(question.lower().strip().rstrip('?.').split())

    aliases = {
        'show the most important revenue or order-value trend in this dataset':
            'revenue by month',
        'what does the data show about customer review performance':
            'average review score by month',
        'which states or segments have the highest late-delivery risk':
            'late delivery rate by state',
        'revenue trend': 'revenue by month'
    }

    text = aliases.get(text, text)

    # Normalize common question formats.
    text = re.sub(
        r'^(?:please )?(?:what (?:is|are|was|were) |'
        r'show(?: me)? |calculate |give me |tell me |find )',
        '',
        text
    )

    text = re.sub(r'^the ', '', text)
    text = re.sub(
        r'^total (?=revenue|orders|delivered orders)',
        '',
        text
    )

    text = re.sub(
        r'^how many orders were delivered(?= by | in | during |$)',
        'delivered orders',
        text
    )

    text = re.sub(
        r'^how many orders were placed(?= by | in | during |$)',
        'orders',
        text
    )

    text = re.sub(
        r'^how many (orders|delivered orders)'
        r'(?: are there| were there)?(?= by | in | during |$)',
        r'\1',
        text
    )

    text = re.sub(
        r'^how much revenue(?: did we generate| was generated)?'
        r'(?= by | in | during |$)',
        'revenue',
        text
    )

    text = re.sub(
        r'^(?:monthly revenue(?: trends?)?|revenue trends? by month)$',
        'revenue by month',
        text
    )

    text = re.sub(
        r'^which (state|region) has the highest '
        r'(revenue|orders|delivered orders|late delivery rate|'
        r'average review score|average delivery days)$',
        r'\2 by \1',
        text
    )

    pattern = '|'.join(
        re.escape(metric)
        for metric in sorted(METRICS, key=len, reverse=True)
    )

    match = re.fullmatch(
        rf'({pattern})'
        r'(?: by (state|region|month))?'
        r'(?: in ([a-z]{2}))?'
        r'(?: during (20\d{2}-(?:0[1-9]|1[0-2])))?',
        text
    )

    if not match:
        return None

    metric, dimension, state, month = match.groups(default='')
    state = state.upper()

    valid_states = set().union(*REGIONS.values())

    if state and state not in valid_states:
        return None

    return Request(metric, dimension, state, month)

def compile_sql(request):
    metric = METRICS[request.metric]
    dimension = DIMENSIONS.get(request.dimension, '')

    columns = f'{metric["sql"]} AS value'

    if dimension:
        columns = f'{dimension}, {columns}'

    sql = f'SELECT {columns} FROM order_fact'
    filters = []

    if request.state:
        valid_states = set().union(*REGIONS.values())

        if request.state not in valid_states:
            raise ValueError('Unknown state')

        filters.append(f"customer_state = '{request.state}'")

    if request.month:
        if not re.fullmatch(r'20\d{2}-(0[1-9]|1[0-2])', request.month):
            raise ValueError('Invalid month')

        filters.append(f"month = '{request.month}'")

    if filters:
        sql += ' WHERE ' + ' AND '.join(filters)

    if dimension:
        sql += f' GROUP BY {dimension} ORDER BY {dimension}'

    return sql

def independent_result(fact, request):
    frame = fact

    if request.state:
        frame = frame[frame.customer_state.eq(request.state)]

    if request.month:
        frame = frame[frame.month.eq(request.month)]

    metric = METRICS[request.metric]
    dimension = DIMENSIONS.get(request.dimension, '')
    operation = metric['operation']

    # Calculate the same metric independently using pandas.
    if dimension:
        grouped = frame.groupby(dimension, dropna=False)

        if operation == 'count':
            values = grouped.size()

        elif operation == 'sum':
            values = grouped[metric['column']].sum(min_count=1)

        else:
            values = grouped[metric['column']].mean()

        return values.rename('value').reset_index()

    if operation == 'count':
        value = len(frame)

    elif operation == 'sum':
        value = frame[metric['column']].sum(min_count=1)

    else:
        value = frame[metric['column']].mean()

    return pd.DataFrame({'value': [value]})

def equivalent(left, right):
    if list(left.columns) != list(right.columns):
        return False

    if len(left) != len(right):
        return False

    for column in left.columns:
        if column == 'value':
            matches = np.allclose(
                left[column].astype(float),
                right[column].astype(float),
                rtol=1e-8,
                atol=1e-6,
                equal_nan=True
            )

            if not matches:
                return False

        else:
            left_values = left[column].fillna('').astype(str)
            right_values = right[column].fillna('').astype(str)

            if not left_values.equals(right_values):
                return False

    return True

def format_value(metric, value):
    if metric == 'revenue':
        return f'R${value:,.2f}'

    if metric == 'late delivery rate':
        return f'{value:.2%}'

    if metric in ('orders', 'delivered orders'):
        return f'{value:,.0f}'

    return f'{value:,.4f}'

def answer(question, fact, execute):
    request = interpret(question)

    if request is None:
        return {
            'kind': 'cannot_answer',
            'message': (
                'Specify a metric and optional state, month or grouping. '
                'Examples: revenue by month; orders in SP; '
                'late delivery rate by state. '
                'Unsupported or causal questions are not guessed.'
            )
        }

    sql = compile_sql(request)
    result = execute(sql)

    expected = independent_result(fact, request)

    # Withhold results when SQL and pandas calculations disagree.
    if not equivalent(result, expected):
        return {
            'kind': 'cannot_answer',
            'message': (
                'SQL and independent calculation disagree. '
                'Result withheld.'
            ),
            'sql': sql
        }

    valid = result.dropna(subset=['value'])

    no_orders = (
        not valid.empty
        and not request.dimension
        and request.metric == 'orders'
        and valid.value.iloc[0] == 0
    )

    if valid.empty or no_orders:
        return {
            'kind': 'cannot_answer',
            'message': 'No matching observations for this scope.',
            'sql': sql
        }

    if request.dimension:
        highest = valid.value.max()

        groups = valid.loc[
            valid.value.eq(highest)
        ].iloc[:, 0].astype(str)

        value = format_value(request.metric, highest)

        message = (
            f'Highest {request.metric}: '
            f'{", ".join(groups)} ({value}).'
        )

    else:
        value = format_value(request.metric, valid.value.iloc[0])
        message = f'{request.metric.capitalize()}: {value}.'

    description = METRICS[request.metric]['description']

    return {
        'kind': 'answer',
        'sql': sql,
        'result': result,
        'answer': message,
        'evidence': [
            'SQL result matches an independent pandas aggregation.'
        ],
        'caveat': description,
        'next_step': 'Compare by state, region or month.',
        'schema_context': 'order_fact: one row per order',
        'semantic_context': description,
        'verification': 'matched'
    }

