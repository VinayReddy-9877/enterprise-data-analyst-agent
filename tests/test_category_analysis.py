import sqlite3

import pandas as pd
import pytest

from src.category_analysis import answer_category, interpret_category, category_sql


@pytest.mark.parametrize('question', ['Revenue by category', 'Show revenue by product category', 'Which category has the highest revenue?', 'items sold by category in SP during 2018-01'])
def test_category_questions(question):
    assert interpret_category(question) is not None


@pytest.mark.parametrize('question', ['revenue by category; DROP TABLE category_sales', 'revenue by category in ZZ', 'revenue by category during 2018-99', 'profit by category'])
def test_unsupported_questions(question):
    assert interpret_category(question) is None


def test_join_and_verification():
    sales = pd.DataFrame({'category_key': ['a', 'b'], 'region': ['South', 'Southeast'], 'customer_state': ['RS', 'SP'], 'month': ['2018-01'] * 2, 'revenue': [12., 20.], 'items_sold': [1, 1]})
    categories = pd.DataFrame({'category_key': ['a', 'b'], 'category': ['A', 'B']})
    items = sales.merge(categories, on='category_key')
    with sqlite3.connect(':memory:') as db:
        sales.to_sql('category_sales', db, index=False)
        categories.to_sql('product_category', db, index=False)
        execute = lambda query: pd.read_sql_query(query, db)
        assert answer_category('revenue by category', items, execute, 'Analyst')['verification'] == 'matched'
        assert answer_category('revenue by category', items, execute, 'South manager')['kind'] == 'cannot_answer'
        assert answer_category('items sold by category in RS', items, execute, 'South manager')['verification'] == 'matched'
