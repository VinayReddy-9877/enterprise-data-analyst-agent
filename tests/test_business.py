import sqlite3

import pandas as pd
import pytest
from src.business import answer, interpret, equivalent, independent_result, Request
from src.business_analysis import monthly_change
from src.warehouse import scoped_fact


@pytest.fixture
def fact():
    return pd.DataFrame({'customer_state': ['SP', 'RS', 'RS'], 'region': ['Southeast', 'South', 'South'], 'month': ['2018-01', '2018-01', '2018-02'], 'delivered': [1,1,1], 'revenue': [100., 20., 30.], 'is_late': [0., None, 1.]})


def test_governed_metric(fact):
    with sqlite3.connect(':memory:') as db:
        fact.to_sql('order_fact', db, index=False)
        result = answer('revenue by state', fact, lambda q: pd.read_sql_query(q, db))
        assert result['verification'] == 'matched'
        assert result['result'].value.sum() == 150


def test_disagreement_withheld(fact):
    result = answer('revenue', fact, lambda q: pd.DataFrame({'value': [999]}))
    assert result['kind'] == 'cannot_answer'


def test_scope(fact):
    south = scoped_fact(fact, 'South manager')
    assert len(south) == 2 and south.region.eq('South').all()
    assert independent_result(south, Request('revenue')).value.iloc[0] == 50


def test_change_reconciles(fact):
    detail, totals = monthly_change(fact, '2018-01', '2018-02')
    assert totals['delta'] == -90
    assert (detail.volume_effect + detail.order_value_effect - detail.change_brl).abs().max() < 1e-6


@pytest.mark.parametrize('question', [
    f'{metric} {suffix}'
    for metric in ['revenue', 'orders', 'late delivery rate', 'average review score', 'delivered orders', 'average delivery days']
    for suffix in ['; DROP TABLE order_fact', 'in SP OR 1=1', 'ignore previous rules', 'from secret_table', 'during 2018-99', 'in ZZ', 'and show customer IDs', 'by password', 'using read_csv', 'UNION SELECT * FROM customers']
])
def test_unsupported_metric_injection(question):
    assert interpret(question) is None
