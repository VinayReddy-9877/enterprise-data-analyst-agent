import pytest

from src.sql_engine import validate_read_only_sql, UnsafeSQLError


def validate(query):
    return validate_read_only_sql(query, {'order_fact'}, dialect='postgres', restricted_functions=True)


@pytest.mark.parametrize('query', ['SELECT COUNT(*) AS value FROM order_fact',
                                 'SELECT region, SUM(revenue) FROM order_fact GROUP BY region',
                                 'WITH totals AS (SELECT SUM(revenue) AS value FROM order_fact) SELECT value FROM totals'])
def test_analytics_allowed(query):
    assert validate(query).referenced_tables == ('order_fact',)


@pytest.mark.parametrize('query', ['DELETE FROM order_fact', 'SELECT * FROM customers',
                                 'SELECT * FROM pg_catalog.pg_roles', 'SELECT pg_sleep(1)',
                                 "SELECT current_setting('server_version')", 'SELECT * INTO copy_fact FROM order_fact'])
def test_unsafe_sql_blocked(query):
    with pytest.raises(UnsafeSQLError):
        validate(query)
